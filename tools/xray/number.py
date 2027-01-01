"""Train the network that tells which tooth is which on a panoramic: web/xray/numbers.onnx.

It sees the whole picture at once, at low resolution, because a tooth's number depends on its neighbours and
on its side of the mouth. It learns from 598 panoramics on which every tooth is outlined and numbered. A first
network then numbers the other training panoramics wherever it is sure, and a second one learns from both.

python tools/xray/number.py train  --data <folder> --out first.pt
python tools/xray/number.py guess  --data <folder> --model first.pt --guessed <folder>
python tools/xray/number.py train  --data <folder> --init first.pt --guessed <folder> --steps 8000 --out second.pt
python tools/xray/number.py export --model second.pt --out web/xray/numbers.onnx
"""

import argparse
import hashlib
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
sys.path.insert(0, str(Path(__file__).parent.parent))
import data as D  # noqa: E402
from train import MEAN, STD, rest  # noqa: E402

ENCODER, WIDTH, HEIGHT = "tu-tf_efficientnetv2_b0.in1k", 768, 384
AREA = (0.152, 0.22, 0.848, 0.88)  # what the page reads of a panoramic, as in image.mjs
WIDE = 1.18  # guessed films are kept with this much room around that, to be shifted and turned
MIRROR = [0] + [1 + D.FDI.index({1: 2, 2: 1, 3: 4, 4: 3}[f // 10] * 10 + f % 10) for f in D.FDI]
UNSURE = 255


def build(pretrained=True):
    import segmentation_models_pytorch as smp

    return smp.Unet(ENCODER, encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=1 + len(D.FDI), decoder_channels=(192, 96, 64, 48, 32))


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
    """films: [(picture, numbers)] as arrays on disk. guessed: pictures from guess(), for half of the views."""

    def __init__(self, films, guessed, length):
        self.films, self.guessed, self.length = films, guessed, length

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        rng = random.Random(torch.randint(1 << 40, (1,)).item())
        if self.guessed and rng.random() < 0.5:
            f = rng.choice(self.guessed)
            image, label = cv2.imread(f, cv2.IMREAD_GRAYSCALE), cv2.imread(f[:-4] + ".png", cv2.IMREAD_GRAYSCALE)
            M = move(image.shape[1], image.shape[0], rng, (0, 0, 1, 1))
        else:
            image, label = (np.asarray(np.load(f, mmap_mode="r")) for f in rng.choice(self.films))
            M = move(image.shape[1], image.shape[0], rng)
        x, y = view(image, M).astype(np.float32) / 255, view(label, M, nearest=True)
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
            w, h = int(rng.uniform(0.45, 0.95) * WIDTH), int(rng.uniform(0.6, 1) * HEIGHT)
            left, top, a, b = rng.randint(0, WIDTH - w), rng.randint(0, HEIGHT - h), (WIDTH - w) // 2, (HEIGHT - h) // 2
            part = [m[top : top + h, left : left + w].copy() for m in (x, y)]
            x, y = np.zeros_like(x), np.zeros_like(y)
            x[b : b + h, a : a + w], y[b : b + h, a : a + w] = part
        return torch.from_numpy((np.clip(x, 0, 1).astype(np.float32) - MEAN) / STD)[None], torch.from_numpy(y.astype(np.int64))


class Reader(torch.nn.Module):
    """What the page runs: the picture and its mirror image, and from both the tooth at every place, or 0
    where there is none or it isn't sure."""

    def __init__(self, net, least=0.5):
        super().__init__()
        self.net, self.least = net, least
        self.register_buffer("mirror", torch.tensor(MIRROR))

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        chance = self.net(torch.cat([x, x.flip(3)])).softmax(1)
        chance, best = ((chance[0] + chance[1].flip(2)[self.mirror]) / 2).max(0)
        return best.float() * (chance > self.least).float()


def read(net, image, least=0.5):
    """(the tooth at every place of the view, how the picture was moved there)"""
    height, width = image.shape
    left, top, right, bottom = D.content(image)
    M = move(right - left, bottom - top)
    M[:, 2] -= M[:, :2] @ (left, top)
    step = max(1, int(1 / (M[0, 0] * 1.5)))
    small = cv2.resize(image, (width // step, height // step), interpolation=cv2.INTER_AREA) if step > 1 else image
    x = (view(small, M @ np.diag([step, step, 1.0])).astype(np.float32) / 255 - MEAN) / STD
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        return Reader(net, least).cuda()(torch.from_numpy(x)[None, None].cuda()).cpu().numpy().astype(int), M


def check(net, root):
    """How many teeth on the held-out films get their own number."""
    net.eval()
    right = beside = total = 0
    for f, g in D.asuncion(root, "val"):
        seen, M = read(net, np.array(np.load(f)))
        label = view(np.asarray(np.load(g)), M, nearest=True)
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
    net = build().cuda().to(memory_format=torch.channels_last)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location="cuda"))
    average = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998), use_buffers=True)
    guessed = [str(f) for f in sorted(Path(args.guessed).glob("*.jpg"))] if args.guessed else []
    films = list(D.asuncion(args.data))
    print(len(films), "numbered films and", len(guessed), "guessed", flush=True)
    optimiser = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.03)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.steps, pct_start=0.1)
    for step, (x, y) in enumerate(torch.utils.data.DataLoader(Views(films, guessed, args.steps * args.batch), args.batch, num_workers=5, pin_memory=True), 1):
        began = time.monotonic()
        x, y = x.cuda(non_blocking=True).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last), y.cuda(non_blocking=True)
        with torch.autocast("cuda", torch.bfloat16):
            out = net(x)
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
            check(average.module, args.data)
            net.train()
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in average.module.state_dict().items()}, args.out)
        rest(began, args.duty)


def guess(args):
    """Numbers the training panoramics that nobody numbered."""
    net, folder = build(False).cuda().eval(), Path(args.guessed)
    net.load_state_dict(torch.load(args.model, map_location="cuda"))
    folder.mkdir(parents=True, exist_ok=True)
    large, shared = 1.35, D.shared(args.data)
    size = tuple(round(v * WIDE * large) for v in (WIDTH, HEIGHT))
    for _, films in D.panoramics(args.data, "train"):
        for s in films:
            out = folder / (s["name"].replace("/", "_") + ".png")
            if out.exists() or s["name"] in shared:
                continue
            image = np.asarray(s["image"]())
            seen, M = read(net, image, 0.7)
            seen, sure = np.where(seen == 0, UNSURE, seen), read(net, image, 0)[0]
            seen = np.where((seen == UNSURE) & (sure == 0), 0, seen).astype(np.uint8)
            to_wide = np.array([[large, 0, size[0] / 2 - WIDTH / 2 * large], [0, large, size[1] / 2 - HEIGHT / 2 * large], [0, 0, 1]])
            cv2.imwrite(str(out.with_suffix(".jpg")), view(image, (to_wide @ np.vstack([M, [0, 0, 1]]))[:2], size), [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(out), cv2.warpAffine(seen, to_wide[:2], size, flags=cv2.INTER_NEAREST, borderValue=UNSURE))


def export(args):
    import onnx
    import onnxruntime
    from export_onnx import half_weights

    net = build(False)
    net.load_state_dict(torch.load(args.model, map_location="cpu"))
    reader, x = Reader(net.float()).eval(), torch.randn(1, 1, HEIGHT, WIDTH)
    torch.onnx.export(reader, x, args.out, input_names=["image"], output_names=["numbers"], opset_version=17, dynamo=False)
    onnx.save(half_weights(onnx.load(args.out)), args.out)
    with torch.no_grad():
        same = (onnxruntime.InferenceSession(args.out).run(None, {"image": x.numpy()})[0] == reader(x).numpy()).mean()
    print(f"like PyTorch at {same:.2%} of the places; bytes: {Path(args.out).stat().st_size}, sha256: {hashlib.sha256(Path(args.out).read_bytes()).hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("train", "guess", "export"))
    parser.add_argument("--data", help="see data.py")
    parser.add_argument("--model")
    parser.add_argument("--out")
    parser.add_argument("--init", help="go on from this model")
    parser.add_argument("--guessed", help="folder of the films that a model numbered")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--duty", default="1", help="share of the time the GPU may be busy, or a file that holds it and may change")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    {"train": train, "guess": guess, "export": export}[args.what](args)


if __name__ == "__main__":
    main()
