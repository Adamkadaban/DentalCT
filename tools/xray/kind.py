"""Train the check that tells what a picture shows before it is read: a panoramic or a small film, and
how large the teeth are in it.

Screenshots and crops come in any shape and size, and the models need teeth at the size they learned
from. This is a small network on a 192-pixel thumbnail. It prints how it does on films it hasn't seen and
writes web/xray/kind.bin (float16 weights in order).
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

SIDE = 192
SURE = 2.5  # how sure it has to be of a panoramic: bitewings full of fillings come closest, and are far more common than cut-out panoramics
WIDTHS = (2, 12, 24, 36, 48, 72, 96)


class Views(torch.utils.data.Dataset):
    """groups: [(share, films, whether they are panoramics)]."""

    def __init__(self, groups, length):
        self.groups, self.length = groups, length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = random.Random(torch.randint(1 << 40, (1,)).item())
        _, films, panoramic = rng.choices(self.groups, [g[0] for g in self.groups])[0]
        image, size, *teeth = rng.choice(films)
        if teeth and rng.random() < 0.75:
            image = changed(image, teeth[0], rng)
        image, size = view(image, size, bool(panoramic), rng)
        return torch.from_numpy(thumbnail(image)), torch.tensor(float(panoramic)), torch.tensor(np.log2(size), dtype=torch.float32)


class Kind(torch.nn.Module):
    """Six 3x3 convolutions with stride 2, then the average and the maximum of each channel. Out: the score
    of a panoramic; how much longer than a whole small film the long side is, in doublings; the same for
    a whole panoramic."""

    def __init__(self):
        super().__init__()
        self.convs = torch.nn.ModuleList(torch.nn.Conv2d(a, b, 3, 2, 1) for a, b in zip(WIDTHS, WIDTHS[1:]))
        self.last = torch.nn.Linear(2 * WIDTHS[-1], 3)

    def forward(self, x):
        for c in self.convs:
            x = F.relu(c(x))
        return self.last(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))


def thumbnail(image):
    """The picture averaged into boxes so that its long side is 192, at the top left, and where it is. Must
    match kindInput() in image.mjs."""
    h, w = image.shape
    H, W = (max(1, int(SIDE * v / max(h, w) + 0.5)) for v in (h, w))
    ys, xs = [np.floor(np.arange(n + 1) * s / n).astype(int) for n, s in ((H, h), (W, w))]
    y1, x1 = np.maximum(ys[1:], ys[:-1] + 1), np.maximum(xs[1:], xs[:-1] + 1)
    total = np.pad(image.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    box = total[y1][:, x1] - total[ys[:-1]][:, x1] - total[y1][:, xs[:-1]] + total[ys[:-1]][:, xs[:-1]]
    small = box / np.outer(y1 - ys[:-1], x1 - xs[:-1])
    out = np.zeros((2, SIDE, SIDE), np.float32)
    out[0, :H, :W] = (small - small.mean()) / (small.std() + 1e-3)
    out[1, :H, :W] = 1
    return out


def changed(image, teeth, rng):
    """A bitewing as another clinic would take it. All of ours show the same thick plastic tab between the
    jaws, and few have many fillings, which from afar make one look like a panoramic."""
    image = np.array(image)
    h, w = image.shape
    if rng.random() < 0.6:  # no tab, or just a thin line of it
        gap = (cv2.dilate(teeth, np.ones((5, 5), np.uint8)) == 0) & (image > 40) & (image < 235)
        gap[: int(h * 0.25)] = gap[int(h * 0.75) :] = False
        image[gap] = np.clip(np.random.default_rng(rng.randrange(1 << 30)).normal(rng.uniform(8, 35), 5, int(gap.sum())), 0, 255)
        if rng.random() < 0.5:
            y, tilt = h * rng.uniform(0.42, 0.58), rng.uniform(-0.12, 0.12) * h
            cv2.line(image, (int(w * rng.uniform(0, 0.4)), int(y - tilt)), (int(w * rng.uniform(0.6, 1)), int(y + tilt)), rng.randint(60, 130), rng.randint(4, 22))
    if rng.random() < 0.7:
        near = np.zeros((h, w), np.uint8)
        near[int(h * 0.22) : int(h * 0.78)] = 1
        ys, xs = np.nonzero((teeth > 0) & (near > 0))
        patch = np.zeros((h, w), np.uint8)
        for _ in range(rng.randint(3, 16) if len(ys) else 0):
            i = rng.randrange(len(ys))
            a, b = rng.uniform(0.025, 0.1) * w, rng.uniform(0.02, 0.07) * w
            turns = np.sort([rng.uniform(0, 2 * np.pi) for _ in range(10)])
            points = [(xs[i] + a * rng.uniform(0.6, 1) * np.cos(t), ys[i] + b * rng.uniform(0.6, 1) * np.sin(t)) for t in turns]
            cv2.fillPoly(patch, [np.round(points).astype(np.int32)], rng.randint(215, 255))
        image = np.where((patch > 0) & (teeth > 0), patch, image)
    return image


def view(image, size, panoramic, rng):
    """What a person might open: a crop, a screenshot with borders, a turned or darker copy. size: how long
    its long side is, in whole films. Gives the picture and its new size."""
    per_pixel = size / max(image.shape)
    if not panoramic and rng.random() < 0.3:  # films have round corners, on black or white
        h, w = image.shape
        r = int(min(h, w) * rng.uniform(0.05, 0.3))
        inside = np.zeros(image.shape, np.uint8)
        cv2.rectangle(inside, (r, 0), (w - r, h), 1, -1)
        cv2.rectangle(inside, (0, r), (w, h - r), 1, -1)
        for x in (r, w - r):
            for y in (r, h - r):
                cv2.circle(inside, (x, y), r, 1, -1)
        image = np.where(inside > 0, image, rng.choice([0, 0, 255])).astype(np.uint8)
    if rng.random() < 0.65:
        h, w = image.shape
        long = rng.uniform(0.25 if panoramic else 0.3, 1) * max(h, w)
        short = long * rng.uniform(0.45, 1)
        cw, ch = (long, short) if rng.random() < 0.75 else (short, long)
        cw, ch = min(w, int(cw)), min(h, int(ch))
        x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
        image = image[y : y + ch, x : x + cw]
    if rng.random() < 0.25:
        pads = [int(max(image.shape) * rng.uniform(0, 0.35)) for _ in range(4)]
        image = cv2.copyMakeBorder(image, *pads, cv2.BORDER_CONSTANT, value=rng.choice([0, 0, 30, 60, 240, 255]))
    if rng.random() < 0.5:
        image = image[:, ::-1]
    if not panoramic and rng.random() < 0.5:
        image = np.rot90(image, rng.randrange(4))
    if rng.random() < 0.3:
        image = cv2.GaussianBlur(np.ascontiguousarray(image), (0, 0), rng.uniform(0.5, 2.5))
    image = 255 * (np.ascontiguousarray(image) / 255.0) ** rng.uniform(0.6, 1.7)
    return image, per_pixel * max(image.shape)


def shrink(s):
    """A film at 640 pixels, and its long side in whole films."""
    image = np.asarray(s["image"]())
    h, w = image.shape
    size = 1.0 if s["panoramic"] else s["factor"] * max(h, w) / D.WIDTH
    k = 640 / max(h, w)
    return cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else np.array(image), size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    rng, root = random.Random(0), args.data

    def take(films, n):
        films = list(films)
        return [shrink(s) for s in rng.sample(films, min(n, len(films)))]

    bitewings = []
    for s in D.tichy(root):
        image, size = shrink(s)
        layers = cv2.imread(str(Path(root) / "layers" / (s["name"] + ".png")))  # from layers.py
        bitewings.append((image, size, (cv2.resize(layers[..., 1:].max(2), image.shape[::-1]) > 110).astype(np.uint8)))
    groups = [  # (share, films, panoramic)
        (0.2, [b for i, b in enumerate(bitewings) if i % 5], 0),
        (0.12, take(D.lesions(root, "train"), 500), 0),
        (0.08, take(D.pearl(root, "train"), 400), 0),
        (0.08, take(D.denpar(root, "train"), 400), 0),
        (0.06, take(D.ankara(root, "train"), 300), 0),
        (0.07, take(D.dentiro(root, "train"), 300), 0),
        (0.15, take(D.cluj(root), 600), 1),
        (0.1, take(D.panoradent(root, "train"), 400), 1),
        (0.1, take(D.mopg7(root), 500), 1),
        (0.1, take(D.hybrid(root), 700), 1),
    ]
    torch.manual_seed(0)
    model = Kind()
    optimiser = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, args.steps)
    cv2.setNumThreads(1)
    for step, (x, y, z) in enumerate(torch.utils.data.DataLoader(Views(groups, args.steps * 48), 48, num_workers=args.workers)):
        out = model(x)
        guess = torch.where(y > 0, out[:, 2], out[:, 1])
        loss = F.binary_cross_entropy_with_logits(out[:, 0], y) + F.smooth_l1_loss(guess, z, beta=0.2)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        if step % 1000 == 0:
            print("step", step, "loss", round(loss.item(), 3), flush=True)
    with torch.no_grad():
        model.last.bias[0] -= SURE
    np.concatenate([p.detach().numpy().ravel() for p in model.parameters()]).astype("<f2").tofile(args.out)
    print("bytes", args.out.stat().st_size)
    model.eval()
    tests = {
        "bitewings": ([b[:2] for i, b in enumerate(bitewings) if i % 5 == 0], 0),
        "bitewings, other clinics": (take(D.dutch(root, "all"), 425), 0) if (Path(root) / "dutch").exists() else ([], 0),
        "periapicals": (take(D.lesions(root, "test"), 137) + take(D.pearl(root, "val"), 60), 0),
        "periapicals, other clinics": (take(D.mmdental(root), 261), 0),
        "single teeth, another clinic": (take(D.dentiro(root, "val"), 200), 0),
        "panoramics": (take(D.panoradent(root, "test"), 180), 1),
        "panoramics, other clinics": (take(D.cluj(root, "test_alte_cabinete/Ext-validation"), 180), 1),
    }
    with torch.no_grad():
        for name, (films, panoramic) in tests.items():
            for how in ("as they are", "cropped, framed, turned"):
                if not films:
                    continue
                views = [(f[0], f[1]) if how == "as they are" else view(*f, bool(panoramic), rng) for f in films for _ in range(1 if how == "as they are" else 4)]
                out = model(torch.tensor(np.stack([thumbnail(v) for v, _ in views]))).numpy()
                off = 2.0 ** np.abs(out[:, 1 + panoramic] - np.log2([s for _, s in views]))
                print(f"{name}, {how}: {np.mean((out[:, 0] > 0) == bool(panoramic)):.1%} right of {len(views)}; size off by a factor of {np.median(off):.2f} in the middle case, {np.percentile(off, 90):.2f} in one of ten", flush=True)


if __name__ == "__main__":
    main()
