"""Train the check that tells panoramics from small films by what is in the picture.

A shape-based guess fails on screenshots and crops. This is a small network on a 64x48 thumbnail; it
prints its accuracy on films it hasn't seen and writes web/xray/kind.bin (float32 weights in order).
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402

W, H = 64, 48
WIDTHS = (1, 12, 24, 32, 48)


class Kind(torch.nn.Module):
    """Four 3x3 convolutions with stride 2, then the average and the maximum of each channel."""

    def __init__(self):
        super().__init__()
        self.convs = torch.nn.ModuleList(torch.nn.Conv2d(a, b, 3, 2, 1) for a, b in zip(WIDTHS, WIDTHS[1:]))
        self.last = torch.nn.Linear(2 * WIDTHS[-1], 1)

    def forward(self, x):
        for c in self.convs:
            x = F.relu(c(x))
        return self.last(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))[:, 0]


def thumbnail(image):
    """Averages the picture into 64x48 boxes, ignoring its proportions. Must match kindInput() in image.mjs."""
    h, w = image.shape
    ys, xs = [np.floor(np.arange(n + 1) * s / n).astype(int) for n, s in ((H, h), (W, w))]
    total = np.pad(image.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    box = total[ys[1:]][:, xs[1:]] - total[ys[:-1]][:, xs[1:]] - total[ys[1:]][:, xs[:-1]] + total[ys[:-1]][:, xs[:-1]]
    small = box / np.outer(np.diff(ys), np.diff(xs))
    return ((small - small.mean()) / (small.std() + 1e-3)).astype(np.float32)


def view(image, panoramic, rng):
    """What a person might open: a crop, a screenshot with borders, a turned or inverted copy."""
    h, w = image.shape
    if rng.random() < 0.7:
        least = 0.6 if panoramic else 0.35
        cw, ch = int(w * rng.uniform(least, 1)), int(h * rng.uniform(least, 1))
        x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
        image = image[y : y + ch, x : x + cw]
    if rng.random() < 0.25:
        a, b = [int(s * rng.uniform(0, 0.25)) for s in image.shape]
        image = cv2.copyMakeBorder(image, a, a, b, b, cv2.BORDER_CONSTANT, value=rng.choice([0, 0, 30, 255]))
    if rng.random() < 0.5:
        image = image[:, ::-1]
    if not panoramic and rng.random() < 0.5:
        image = np.rot90(image, rng.randrange(4))
    image = 255 * (np.ascontiguousarray(image) / 255.0) ** rng.uniform(0.6, 1.7)
    return thumbnail(image)


def shrink(s):
    image = np.asarray(s["image"]())
    k = 640 / max(image.shape)
    return cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else np.array(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    args = parser.parse_args()
    rng = random.Random(0)
    root = args.data
    take = lambda films, n: [shrink(s) for s in rng.sample(films, min(n, len(films)))]  # noqa: E731
    sets = {
        "train": (
            take(list(D.lesions(root, "train")), 600) + take(list(D.pearl(root, "train")), 500) + take(list(D.denpar(root, "train")), 500) + [shrink(s) for i, s in enumerate(D.tichy(root)) if i % 5],
            take(list(D.cluj(root)), 700) + take(list(D.panoradent(root, "train")), 500),
        ),
        "test": (
            take(list(D.lesions(root, "test")), 200) + take(list(D.pearl(root, "test")), 200) + take(list(D.denpar(root, "test")), 100) + [shrink(s) for i, s in enumerate(D.tichy(root)) if i % 5 == 0],
            take(list(D.cluj(root, "test_alte_cabinete/Ext-validation")), 180) + take(list(D.panoradent(root, "test")), 180),
        ),
    }
    torch.manual_seed(0)
    model = Kind()
    optimiser = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 4e-3, args.steps)
    for _ in range(args.steps):
        y = [i % 2 for i in range(48)]
        x = torch.tensor(np.stack([view(rng.choice(sets["train"][k]), bool(k), rng) for k in y]))[:, None]
        loss = F.binary_cross_entropy_with_logits(model(x), torch.tensor(y, dtype=torch.float32))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    model.eval()
    with torch.no_grad():
        for name, how in (("as they are", lambda a, p: thumbnail(a)), ("cropped, framed, turned", lambda a, p: view(a, p, rng))):
            for k, kind in enumerate(("small films", "panoramics")):
                score = model(torch.tensor(np.stack([how(a, bool(k)) for a in sets["test"][k] for _ in range(1 if name == "as they are" else 5)]))[:, None]).numpy()
                print(f"{kind}, {name}: {np.mean((score > 0) == bool(k)):.2%} right of {len(score)}")
    np.concatenate([p.detach().numpy().ravel() for p in model.parameters()]).astype("<f4").tofile(args.out)
    print("bytes", args.out.stat().st_size)


if __name__ == "__main__":
    main()
