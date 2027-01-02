"""Train one more output of a findings model: how large the teeth are in what it sees.

Crops, screenshots and single teeth come at any size, and the model needs teeth at the size it learned from.
Its first look at a picture therefore also tells how long the picture is, in whole films, and the page reads
it again if that isn't one. The model itself stays as it is: a small head learns on its encoder's features.

python tools/xray/size.py small     --data <folder> --model small.pt     --out small_size.pt
python tools/xray/size.py panoramic --data <folder> --model panoramic.pt --out panoramic_size.pt

It prints how far off it is on films it hasn't seen. export.py adds the head to the model.
"""

import argparse
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
from train import MEAN, STD, build, rest  # noqa: E402

OVERVIEW = 768 / (0.696 * D.PANORAMIC_WIDTH)  # how much smaller a panoramic is when its teeth are numbered, as in numbers.mjs
SIDE = {"small": 640, "panoramic": 512}
LONG = {"small": D.WIDTH, "panoramic": D.PANORAMIC_WIDTH * OVERVIEW}  # a whole film's long side at the first look
OTHER = 6.09  # by the size of its teeth, a whole panoramic is as long as this many small films


class Size(torch.nn.Module):
    """From the last two levels of the encoder, averages and maxima: the size as a power of two, and the
    spread of that guess as a power of e."""

    def __init__(self, channels=(160, 256)):
        super().__init__()
        self.norm = torch.nn.BatchNorm1d(2 * sum(channels))
        self.a = torch.nn.Linear(2 * sum(channels), 96)
        self.b = torch.nn.Linear(96, 2)

    def forward(self, x):
        return self.b(F.relu(self.a(self.norm(x))))


def pooled(features):
    return torch.cat([t for f in features[-2:] for t in (f.mean((2, 3)), f.amax((2, 3)))], 1)


@torch.no_grad()
def look(encoder, tiles, duty):
    out = []
    for i in range(0, len(tiles), 16):
        began = time.monotonic()
        x = (torch.from_numpy(np.stack(tiles[i : i + 16])).cuda().float() / 255 - MEAN) / STD
        with torch.autocast("cuda", torch.bfloat16):
            features = encoder(x[:, None].expand(-1, 3, -1, -1))
        out.append(pooled([f.float() for f in features[-2:]]).cpu())
        rest(began, duty)
    return torch.cat(out)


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


def part(image, size, rng):
    """A piece of a panoramic in the shape of a small film."""
    h, w = image.shape
    a = int(rng.uniform(0.2, 0.7) * w)
    b = int(min(h, a / rng.uniform(0.7, 1.5)))
    x, y = rng.randint(0, w - a), rng.randint(0, h - b)
    return image[y : y + b, x : x + a], size * max(a, b) / max(h, w)


def enlarged(image, side, long):
    h, w = image.shape
    k = long / max(h, w)
    image = cv2.resize(image, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    h, w = image.shape
    return cv2.copyMakeBorder(image, 0, max(0, side - h), 0, max(0, side - w), cv2.BORDER_CONSTANT, value=0)


def tiles(image, side, long):
    """What the page cuts from a small film."""
    image = enlarged(image, side, long)

    def starts(n):
        count = -(-(n - side) // (side * 3 // 4)) + 1
        return [round(i * (n - side) / (count - 1)) for i in range(count)] if count > 1 else [0]

    return [image[y : y + side, x : x + side] for y in starts(image.shape[0]) for x in starts(image.shape[1])]


def overview(image):
    """What the page sees first of a panoramic: the middle of it, in two looks that share a third."""
    h, w = image.shape
    k = LONG["panoramic"] / max(h, w)
    step = min(1, 1.5 * k)
    small = cv2.resize(image, None, fx=step, fy=step, interpolation=cv2.INTER_AREA) if step < 1 else image
    move = [np.array([[k, 0, -left - w / 2 * k], [0, k, 256 - h * 0.55 * k]]) @ np.diag([1 / step, 1 / step, 1]) for left in (-384, -128)]
    return [cv2.warpAffine(small, m, (512, 512), flags=cv2.INTER_LINEAR) for m in move]


def shrink(s, most):
    """A film at no more than this many pixels, and its long side in whole films."""
    image = np.asarray(s["image"]())
    h, w = image.shape
    size = 1.0 if s["panoramic"] else s["factor"] * max(h, w) / D.WIDTH
    k = most / max(h, w)
    return cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else np.array(image), size


def films(which, root):
    """(share, [(picture, size, where its teeth are)], of the other kind) for training, and sets for testing."""
    rng, most = random.Random(0), 1100 if which == "small" else 1600

    def take(found, n):
        found = list(found)
        return [(*shrink(s, most), None) for s in rng.sample(found, min(n, len(found)))]

    if which == "panoramic":
        small = take(list(D.tichy(root))[:80], 80) + take(D.lesions(root, "train"), 150) + take(D.pearl(root, "train"), 100)
        return [
            (0.22, take(D.cluj(root), 300), False),
            (0.18, take(D.panoradent(root, "train"), 250), False),
            (0.23, take(D.mopg7(root), 300), False),
            (0.27, take(D.hybrid(root), 350), False),
            (0.1, [(image, size / OTHER, None) for image, size, _ in small], True),
        ], {"panoramics": take(D.panoradent(root, "test"), 120), "panoramics, other clinics": take(D.cluj(root, "test_alte_cabinete/Ext-validation"), 120)}
    bitewings = []
    for s in D.tichy(root):
        image, size = shrink(s, most)
        layers = cv2.imread(str(Path(root) / "layers" / (s["name"] + ".png")))  # from layers.py
        bitewings.append((image, size, (cv2.resize(layers[..., 1:].max(2), image.shape[::-1]) > 110).astype(np.uint8)))
    wide = take(D.cluj(root), 150) + take(D.mopg7(root), 150) + take(D.hybrid(root), 150)
    return [
        (0.24, [b for i, b in enumerate(bitewings) if i % 5], False),
        (0.2, take(D.lesions(root, "train"), 350), False),
        (0.16, take(D.pearl(root, "train"), 300), False),
        (0.16, take(D.denpar(root, "train"), 300), False),
        (0.1, take(D.ankara(root, "train"), 200), False),
        (0.14, take(D.dentiro(root, "train"), 250), False),
        (0.12, [(image, size * OTHER, None) for image, size, _ in wide], True),
    ], {
        "bitewings": [b for i, b in enumerate(bitewings) if i % 5 == 0],
        "bitewings, other clinics": take(D.dutch(root, "all"), 150) if (Path(root) / "dutch").exists() else [],
        "periapicals": take(D.lesions(root, "test"), 90) + take(D.pearl(root, "val"), 60),
        "periapicals, other clinics": take(D.mmdental(root), 120),
        "single teeth, another clinic": take(D.dentiro(root, "val"), 150),
    }


def learn(x, y, steps=6000):
    head = Size().cuda()
    optimiser = torch.optim.AdamW(head.parameters(), 2e-3, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, steps)
    for _ in range(steps):
        i = torch.randint(len(x), (256,), device="cuda")
        power, spread = head(x[i]).unbind(1)
        spread = spread.clamp(-3.5, 3)
        loss = ((power - y[i]).abs() * torch.exp(-spread) + spread).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        plan.step()
    return head.eval()


@torch.no_grad()
def read(encoder, head, image, which, duty="1"):
    """The size of a picture without empty margins, as sizeFrom() in image.mjs puts it together."""
    seen = overview(image) if which == "panoramic" else tiles(image, SIDE[which], LONG[which])
    power, spread = head(look(encoder, seen, duty).cuda()).unbind(1)
    weight = torch.exp(-2 * spread.clamp(-5, 3))
    return float((power * weight).sum() / weight.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("which", choices=("small", "panoramic"))
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--views", type=int, default=15000)
    parser.add_argument("--duty", default="1", help="as in train.py")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    panoramic, rng = args.which == "panoramic", random.Random(0)
    state = torch.load(args.model, map_location="cpu")
    net = build(pretrained=False, classes=len(state["segmentation_head.0.bias"]))
    net.load_state_dict(state)
    encoder = net.encoder.cuda().eval()
    groups, tests = films(args.which, args.data)
    seen, sizes, waiting = [], [], []
    for n in range(args.views):
        _, group, other = rng.choices(groups, [g[0] for g in groups])[0]
        image, size, teeth = rng.choice(group)
        if other and not panoramic:
            image, size = part(image, size, rng)
        if teeth is not None and rng.random() < 0.75:
            image = changed(image, teeth, rng)
        if rng.random() < 0.8:
            image, size = view(image, size, panoramic != other, rng)
        side = SIDE[args.which]
        image = enlarged(D.normalise(np.asarray(image, np.float32)), side, LONG[args.which])
        y, x = (rng.randint(0, v - side) for v in image.shape)
        waiting.append(image[y : y + side, x : x + side])
        sizes.append(np.log2(size))
        if len(waiting) == 160 or n == args.views - 1:
            seen.append(look(encoder, waiting, args.duty))
            waiting = []
    head = learn(torch.cat(seen).cuda(), torch.tensor(sizes, dtype=torch.float32).cuda())
    torch.save({k: v.cpu() for k, v in head.state_dict().items()}, args.out)
    for name, group in tests.items():
        for how in ("as they are", "cropped, framed, turned") if group else ():
            views = [(image, size) if how == "as they are" else view(image, size, panoramic, rng) for image, size, _ in group]
            off = []
            for image, size in views:
                image = D.normalise(np.asarray(image, np.float32))
                left, top, right, bottom = D.content(image)
                inner = image[top:bottom, left:right]
                off.append(abs(read(encoder, head, inner, args.which, args.duty) - np.log2(size * max(inner.shape) / max(image.shape))))
            print(f"{name}, {how}: off by a factor of {2 ** np.median(off):.2f} in the middle case of {len(off)}, {2 ** np.percentile(off, 90):.2f} in one of ten", flush=True)


if __name__ == "__main__":
    main()
