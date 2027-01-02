"""Train one more output of the panoramic model: which tooth is which.

A tooth's number depends on its neighbours and on its side of the mouth, so for this the model first sees the
whole jaw in two looks, at a third of the size at which it looks for findings. The model itself stays as it is: a
light decoder learns on its encoder's features. It learns from 598 panoramics on which every tooth is outlined and
numbered. A first decoder then numbers the other training panoramics wherever it is sure, and a second one learns
from both: first on whole jaws, then on the looks. (For the released one, an earlier network that was trained this
way did the numbering.)

python tools/xray/number.py train --data <folder> --model panoramic.pt --out first.pt
python tools/xray/number.py guess --data <folder> --model panoramic.pt --numbers first.pt --guessed <folder>
python tools/xray/number.py train --data <folder> --model panoramic.pt --guessed <folder> --steps 8000 --whole --out whole.pt
python tools/xray/number.py train --data <folder> --model panoramic.pt --guessed <folder> --steps 3000 --lr 4e-4 --numbers whole.pt --out numbers.pt

export.py adds the decoder to the model.
"""

import argparse
import math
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

WIDTH, HEIGHT = 768, 384  # of a whole jaw, and of the guessed films
VIEW = (768, 512)  # the page's view: two looks of 512 x 512 that share their middle third
AREA = (0.152, 0.22, 0.848, 0.88)  # what the page reads of a panoramic, as in image.mjs
WIDE = 1.18  # guessed films are kept with this much room around that, to be shifted and turned
MIRROR = [0] + [1 + D.FDI.index({1: 2, 2: 1, 3: 4, 4: 3}[f // 10] * 10 + f % 10) for f in D.FDI]
UNSURE = 255


class Mix(torch.nn.Module):
    """A wide depthwise convolution and a small network at every place, so that distant teeth see each other."""

    def __init__(self, n, spread=1, grow=3):
        super().__init__()
        self.wide = torch.nn.Conv2d(n, n, 7, padding=3 * spread, dilation=spread, groups=n, bias=False)
        self.norm = torch.nn.BatchNorm2d(n)
        self.a = torch.nn.Conv2d(n, grow * n, 1)
        self.b = torch.nn.Conv2d(grow * n, n, 1)

    def forward(self, x):
        return x + self.b(F.relu(self.a(self.norm(self.wide(x)))))


class Numbers(torch.nn.Module):
    """From the encoder's features at 1/4 to 1/32 of the resolution to the class of every place, at 1/4."""

    def __init__(self, channels=(48, 64, 160, 256), widths=(96, 128, 192, 256), spreads=((1, 1), (1, 2), (1, 2, 3), (1, 2))):
        super().__init__()
        self.side = torch.nn.ModuleList(torch.nn.Sequential(torch.nn.Conv2d(a, b, 1, bias=False), torch.nn.BatchNorm2d(b)) for a, b in zip(channels, widths))
        self.down = torch.nn.ModuleList(torch.nn.Conv2d(b, a, 1) for a, b in zip(widths, widths[1:]))
        self.mix = torch.nn.ModuleList(torch.nn.Sequential(*(Mix(n, s) for s in row)) for n, row in zip(widths, spreads))
        self.last = torch.nn.Sequential(torch.nn.BatchNorm2d(widths[0]), torch.nn.ReLU(), torch.nn.Conv2d(widths[0], 1 + len(D.FDI), 1))

    def forward(self, features):
        x = None
        for k in (3, 2, 1, 0):
            y = self.side[k](features[k])
            x = self.mix[k](y if x is None else y + F.interpolate(self.down[k](x), scale_factor=2, mode="bilinear", align_corners=False))
        return self.last(x)


def half(state):
    return {k: v.half() if v.is_floating_point() else v for k, v in state.items()}


def whole(state):
    return {k: v.float() if v.is_floating_point() else v for k, v in state.items()}


def encoder_of(path):
    state = whole(torch.load(path, map_location="cpu"))
    net = build(pretrained=False, classes=len(state["segmentation_head.0.bias"]))
    net.load_state_dict(state)
    return net.encoder.cuda().eval().requires_grad_(False)


def shaken(scale, width, height, rng):
    """Other machines show more or less of the jaw, and heads are tilted."""
    near, turn = scale * math.exp(rng.gauss(0, 0.11)), math.radians(rng.gauss(0, 3.5))
    sx, sy = near * math.exp(rng.gauss(0, 0.05)), near * math.exp(rng.gauss(0, 0.05))
    return (sx * math.cos(turn), -sy * math.sin(turn), sx * math.sin(turn), sy * math.cos(turn)), (rng.gauss(0, 0.035) * width, rng.gauss(0, 0.04) * height)
def move(width, height, rng=None, area=AREA, size=(WIDTH, HEIGHT)):
    """The matrix from a panoramic to the network's view of it. With rng, shaken."""
    scale = WIDTH / (width * (AREA[2] - AREA[0])) if area == AREA else WIDTH / (width / WIDE)
    turn, off = shaken(scale, width, height, rng) if rng else ((scale, 0, 0, scale), (0, 0))
    M = np.array([[*turn[:2], 0], [*turn[2:], 0]], np.float64)
    middle = ((area[0] + area[2]) / 2 * width + off[0], (area[1] + area[3]) / 2 * height + off[1])
    M[:, 2] = (size[0] / 2, size[1] / 2) - M[:, :2] @ middle
    return M


def view(image, M, size=(WIDTH, HEIGHT), nearest=False):
    return cv2.warpAffine(image, M, size, flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)


def noise(rng, shape, spread):
    return np.random.default_rng(rng.randrange(1 << 30)).normal(0, spread, shape).astype(np.float32)


def broken(x, y, c, rng):
    """Breaks a tooth down to its roots: the crown becomes dark and nameless."""
    spot = y == c
    rows, upper, share = np.flatnonzero(spot.any(1)), c <= 16, rng.uniform(0.35, 0.6)
    cut = rows[0] + (rows[-1] - rows[0]) * (1 - share if upper else share) + np.cumsum(noise(rng, spot.shape[1], 0.8))
    high = np.arange(len(spot))[:, None]
    gone = spot & (high > cut if upper else high < cut)
    soft = cv2.GaussianBlur(cv2.dilate(gone.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.2)
    y[gone] = 0
    return x * (1 - soft) + soft * rng.uniform(0.08, 0.35)


def pulled(x, y, c, rng):
    """Takes a tooth out and fills the gap with what surrounds it."""
    spot = cv2.dilate((y == c).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    fill = cv2.GaussianBlur(x * (1 - spot), (0, 0), 14) / (cv2.GaussianBlur(1 - spot, (0, 0), 14) + 1e-3)
    soft = cv2.GaussianBlur(spot, (0, 0), 2)
    y[y == c] = 0
    return x * (1 - soft) + soft * (fill * rng.uniform(0.75, 1.0) + cv2.GaussianBlur(noise(rng, x.shape, 0.25), (0, 0), 2.5))


class Views(torch.utils.data.Dataset):
    """films: [(picture, numbers)] as arrays on disk. guessed: pictures from guess(), for half of the views.
    size: VIEW for the looks, of which it gives one or the other, or (WIDTH, HEIGHT) for whole jaws."""

    def __init__(self, films, guessed, length, size=VIEW):
        self.films, self.guessed, self.length, self.size = films, guessed, length, size

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        rng, (width, height) = random.Random(torch.randint(1 << 40, (1,)).item()), self.size
        if self.guessed and rng.random() < 0.5:
            f = rng.choice(self.guessed)
            image, label = cv2.imread(f, cv2.IMREAD_GRAYSCALE), cv2.imread(f[:-4] + ".png", cv2.IMREAD_GRAYSCALE)
            M = move(image.shape[1], image.shape[0], rng, (0, 0, 1, 1), self.size)
        else:
            image, label = (np.asarray(np.load(f, mmap_mode="r")) for f in rng.choice(self.films))
            M = move(image.shape[1], image.shape[0], rng, size=self.size)
        x, y = view(image, M, self.size).astype(np.float32) / 255, view(label, M, self.size, nearest=True)
        for change, often, how_many in ((broken, 0.4, (1, 1, 2, 4)), (pulled, 0.35, (1, 1, 2, 3, 6))):
            if rng.random() < often:
                teeth = [c for c in np.unique(y) if 0 < c < UNSURE]
                for c in rng.sample(teeth, min(len(teeth), rng.choice(how_many))):
                    x = change(x, y, c, rng)
        if rng.random() < 0.5:
            x, y = x[:, ::-1].copy(), np.array(MIRROR + [UNSURE] * (256 - len(MIRROR)), np.uint8)[y[:, ::-1]]
        x = np.clip(x, 0, 1) ** rng.uniform(0.6, 1.6) * rng.uniform(0.8, 1.2) + rng.uniform(-0.06, 0.06)
        if rng.random() < 0.3:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.6))
        if rng.random() < 0.4:
            x = x + noise(rng, x.shape, rng.uniform(0.01, 0.05))
        if rng.random() < 0.3:  # a screenshot of a part, which the page puts in the middle
            w, h = int(rng.uniform(0.45, 0.95) * width), int(rng.uniform(0.6, 1) * height)
            left, top, a, b = rng.randint(0, width - w), rng.randint(0, height - h), (width - w) // 2, (height - h) // 2
            part = [m[top : top + h, left : left + w].copy() for m in (x, y)]
            x, y = np.zeros_like(x), np.zeros_like(y)
            x[b : b + h, a : a + w], y[b : b + h, a : a + w] = part
        if self.size == VIEW:
            left = rng.choice((0, width - height))
            x, y = x[:, left : left + height], y[:, left : left + height]
        return torch.from_numpy((np.clip(x, 0, 1).astype(np.float32) - MEAN) / STD)[None], torch.from_numpy(y.astype(np.int64))


def chances(decoder, features, mirrored):
    """The chance of every class at every place, averaged over a picture and its mirror image."""
    straight, flipped = decoder(features).float().softmax(1), decoder(mirrored).float().softmax(1)
    return (straight + flipped.flip(3)[:, torch.tensor(MIRROR, device=flipped.device)]) / 2


@torch.no_grad()
def read(encoder, decoder, image, least=0.5):
    """(the tooth at every place of the view or 0, how the picture was moved there), as the page does it."""
    height, width = image.shape
    left, top, right, bottom = D.content(image)
    M = move(right - left, bottom - top, size=VIEW)
    M[:, 2] -= M[:, :2] @ (left, top)
    step = max(1, int(1 / (M[0, 0] * 1.5)))
    small = cv2.resize(image, (width // step, height // step), interpolation=cv2.INTER_AREA) if step > 1 else image
    x = torch.from_numpy((view(small, M @ np.diag([step, step, 1.0]), VIEW).astype(np.float32) / 255 - MEAN) / STD).cuda()
    x = torch.stack([x[:, :512], x[:, 256:]])[:, None].expand(-1, 3, -1, -1)
    with torch.autocast("cuda", torch.bfloat16):
        looks = chances(decoder, encoder(x)[-4:], encoder(x.flip(3))[-4:])
    ramp = ((torch.arange(192, device="cuda") - 63.5) / 64).clamp(0, 1)  # from one look to the other across what they share
    both = F.pad(looks[0], (0, 64)) * (1 - ramp) + F.pad(looks[1], (64, 0)) * ramp
    chance, best = F.interpolate(both[None], scale_factor=4, mode="bilinear", align_corners=False)[0].max(0)
    return (best * (chance > least)).cpu().numpy(), M


def check(encoder, decoder, root):
    """How many teeth on the held-out films get their own number."""
    decoder.eval()
    right = beside = total = 0
    for f, g in D.asuncion(root, "val"):
        seen, M = read(encoder, decoder, np.array(np.load(f)))
        label = view(np.asarray(np.load(g)), M, VIEW, nearest=True)
        for c in np.unique(label):
            spot = seen[label == c]
            if c and len(spot) > 60:
                total += 1
                if (spot > 0).mean() > 0.3:
                    got = np.bincount(spot[spot > 0]).argmax()
                    right += got == c
                    beside += abs(got - c) == 1
    print(f"  held-out films: {right / total:.1%} of {total} teeth get their number, {beside / total:.1%} their neighbour's", flush=True)


def train(args):
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    encoder, net = encoder_of(args.model), Numbers().cuda()
    if args.numbers:
        net.load_state_dict(whole(torch.load(args.numbers, map_location="cuda")))
    average = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998), use_buffers=True)
    guessed = [str(f) for f in sorted(Path(args.guessed).glob("*.jpg"))] if args.guessed else []
    films = list(D.asuncion(args.data))
    print(len(films), "numbered films and", len(guessed), "guessed", flush=True)
    optimiser = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.03)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.steps, pct_start=0.1)
    for step, (x, y) in enumerate(torch.utils.data.DataLoader(Views(films, guessed, args.steps * args.batch, (WIDTH, HEIGHT) if args.whole else VIEW), args.batch, num_workers=5, pin_memory=True), 1):
        began = time.monotonic()
        x, y = x.cuda(non_blocking=True).expand(-1, 3, -1, -1), y.cuda(non_blocking=True)
        with torch.autocast("cuda", torch.bfloat16):
            with torch.no_grad():
                features = encoder(x)[-4:]
            out = F.interpolate(net(features), scale_factor=4, mode="bilinear", align_corners=False)
        out, known = out.float(), y != UNSURE
        p = out.softmax(1)[:, 1:] * known[:, None]
        t = F.one_hot(torch.where(known, y, 0), out.shape[1]).permute(0, 3, 1, 2)[:, 1:].float()
        there = t.sum((0, 2, 3)) > 0
        dice = 1 - (2 * (p * t).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)
        loss = F.cross_entropy(out, y, label_smoothing=0.02, ignore_index=UNSURE) + dice[there].mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        optimiser.step()
        plan.step()
        average.update_parameters(net)
        if step % 1000 == 0 or step == args.steps:
            print(f"step {step} loss {loss.item():.3f}", flush=True)
            check(encoder, average.module, args.data)
            net.train()
            torch.save(half(average.module.state_dict()), args.out)
        rest(began, args.duty)


def guess(args):
    """Numbers the training panoramics that nobody numbered."""
    encoder, net, folder = encoder_of(args.model), Numbers().cuda().eval(), Path(args.guessed)
    net.load_state_dict(whole(torch.load(args.numbers, map_location="cuda")))
    folder.mkdir(parents=True, exist_ok=True)
    large, shared = 1.35, D.shared(args.data)
    size = tuple(round(v * WIDE * large) for v in (WIDTH, HEIGHT))
    for _, films in D.panoramics(args.data, "train"):
        for s in films:
            out = folder / (s["name"].replace("/", "_") + ".png")
            if out.exists() or s["name"] in shared:
                continue
            image = np.asarray(s["image"]())
            seen, M = read(encoder, net, image, 0.7)
            seen, sure = np.where(seen == 0, UNSURE, seen), read(encoder, net, image, 0)[0]
            seen = np.where((seen == UNSURE) & (sure == 0), 0, seen).astype(np.uint8)
            to_wide = np.array([[large, 0, size[0] / 2 - VIEW[0] / 2 * large], [0, large, size[1] / 2 - VIEW[1] / 2 * large], [0, 0, 1]])
            cv2.imwrite(str(out.with_suffix(".jpg")), view(image, (to_wide @ np.vstack([M, [0, 0, 1]]))[:2], size), [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(out), cv2.warpAffine(seen, to_wide[:2], size, flags=cv2.INTER_NEAREST, borderValue=UNSURE))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("train", "guess"))
    parser.add_argument("--data", required=True, help="see data.py")
    parser.add_argument("--model", required=True, help="the finished panoramic model")
    parser.add_argument("--numbers", help="the decoder that guesses, or to go on from")
    parser.add_argument("--whole", action="store_true", help="learn from whole jaws, an easier start than the looks")
    parser.add_argument("--out")
    parser.add_argument("--guessed", help="folder of the films that a decoder numbered")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--duty", default="1", help="as in train.py")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    {"train": train, "guess": guess}[args.what](args)


if __name__ == "__main__":
    main()
