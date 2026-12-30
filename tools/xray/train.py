"""Train the X-ray model: cavities, teeth, fillings, crowns, root canal fillings, implants, lesions.

Stage "pre" learns from every set at once; stage "fine" shifts the weight to small films. Channels a
set doesn't label are left out of the loss. Needs one GPU with about 14 GB.
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
from photo import photo  # noqa: E402

SIZE = 640
MEAN, STD = 0.45, 0.25
ENCODER = "tu-tf_efficientnetv2_s.in21k_ft_in1k"  # Apache-2.0
N = len(D.CHANNELS)
cv2.setNumThreads(0)


def build(encoder=ENCODER, pretrained=True, classes=N):
    return smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=classes, decoder_channels=(256, 128, 64, 32, 16))


def box_evidence(channel, box, image, warped, corners):
    """What a box says about each pixel of the crop: (surely inside, unknown) masks.

    A filling's box also holds tooth and air. Three-level Otsu sorts its pixels: the brightest are the
    filling, the darkest aren't, the rest are left out. A lesion fills the middle of its box.
    """
    inside = np.zeros(warped.shape, np.uint8)
    cv2.fillConvexPoly(inside, np.round(corners).astype(np.int32), 1)
    inside = inside > 0
    if channel in (D.CARIES, D.LESION):
        core, middle = np.zeros(warped.shape, np.uint8), corners.mean(0)
        a, b = np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[1])
        angle = np.degrees(np.arctan2(*(corners[1] - corners[0])[::-1]))
        share = 1.0 if channel == D.CARIES else 0.85
        cv2.ellipse(core, (tuple(map(float, middle)), (float(a * share), float(b * share)), float(angle)), 1, -1)
        if channel == D.CARIES:  # decay is dark: about 3% of the panoramic boxes sit on metal by mistake
            metal = inside & (warped > 235)
            if metal.sum() > 0.25 * inside.sum():
                return np.zeros(warped.shape, bool), inside
            core[metal] = 0
        return core > 0, inside & (core == 0)
    x, y, w, h = [int(round(v)) for v in box]
    pixels = cv2.GaussianBlur(np.array(image[max(0, y) : y + h, max(0, x) : x + w]), (3, 3), 0) if w > 2 and h > 2 else np.zeros(0)
    if pixels.size < 30 or pixels.max() - pixels.min() < 20:
        return np.zeros(warped.shape, bool), inside
    from skimage.filters import threshold_multiotsu

    try:
        low, high = threshold_multiotsu(pixels, 3, nbins=64)
    except ValueError:
        return np.zeros(warped.shape, bool), inside
    return inside & (warped > high), inside & (warped > low) & (warped <= high)


def fade(image, sample, rng):
    """Turns some of a film's fillings and crowns gray, like composite and old core material. Real films
    have too few of these, and the model took them for cavities. Their label stays the same."""
    image = np.array(image)
    for c, points in sample["polygons"]:
        if c != D.RESTORATION or rng.random() < 0.5:
            continue
        points = np.round(points).astype(np.int32)
        x, y, w, h = cv2.boundingRect(points)
        pad = max(4, round(max(w, h) * 0.25))
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(image.shape[1], x + w + pad), min(image.shape[0], y + h + pad)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        part = image[y0:y1, x0:x1].astype(np.float32)
        mask = np.zeros(part.shape, np.uint8)
        cv2.fillPoly(mask, [points - [x0, y0]], 1)
        around = part[(mask == 0) & (part > np.percentile(part, 30))]
        inside = part[mask > 0]
        if around.size < 50 or inside.size < 50 or np.median(inside) < np.median(around) + 25:
            continue
        # Only the bright material changes, along its own edge rather than the drawn outline.
        bright = cv2.GaussianBlur(((part > (np.median(inside) + np.median(around)) / 2) & (mask > 0)).astype(np.float32), (0, 0), 1.2)
        texture = cv2.GaussianBlur(np.random.default_rng(rng.randrange(1 << 30)).normal(0, 1, part.shape).astype(np.float32), (0, 0), max(1.0, w / rng.uniform(4, 12)))
        blotchy = rng.random() < 0.4  # old fillings can be patchy and as dark as decay
        texture *= (rng.uniform(15, 32) if blotchy else rng.uniform(0, 18)) / max(float(texture.std()), 1e-6)
        gray = np.median(around) + (rng.uniform(-50, 10) if blotchy else rng.uniform(-25, 45)) + (part - np.median(inside)) * rng.uniform(0.3, 1.0) + texture
        image[y0:y1, x0:x1] = np.clip(part * (1 - bright) + gray * bright, 0, 255).astype(np.uint8)
    return image


def as_photo(sample, image, rng):
    """The same film photographed from a screen, with its labels moved along."""
    shot, H = photo(np.ascontiguousarray(image), np.random.default_rng(rng.randrange(1 << 30)))

    def move(points):
        return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)

    size = shot.shape[::-1]
    maps = {k: {c: cv2.warpPerspective(m, H, size) for c, m in sample[k].items()} for k in ("maps", "certain", "guess", "doubt")}
    centres = sample.get("centres")
    grow = float(np.sqrt(abs(np.linalg.det(H[:2, :2] / H[2, 2]))))
    return D.normalise(shot), {**sample, **maps, "factor": sample["factor"] / grow, "polygons": [(c, move(p)) for c, p in sample["polygons"]], "centres": move(centres) if centres is not None and len(centres) else None}


def snap(mask, image):
    """Pulls a hand-drawn outline of something bright onto its real edge."""
    band = max(3, round(np.sqrt(mask.sum()) * 0.12))
    k = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
    core, wide = cv2.erode(mask, k), cv2.dilate(mask, k)
    ring = (wide > 0) & (mask == 0)
    if core.sum() < 30 or ring.sum() < 30:
        return mask
    bright, dark = np.median(image[core > 0]), np.median(image[ring])
    if bright < dark + 30:
        return mask
    soft = cv2.GaussianBlur(image, (0, 0), 1.0)
    return np.where(core > 0, 1, (soft > (bright + dark) / 2) & (wide > 0)).astype(np.uint8)


def crop(sample, rng, focus=0.65):
    """Random affine crop: image, targets and known-pixel masks for the N channels + restoration."""
    image = sample["image"]()
    if not sample["panoramic"]:
        if rng.random() < 0.5:
            image = fade(image, sample, rng)
        if rng.random() < 0.12:
            image, sample = as_photo(sample, image, rng)
    height, width = image.shape
    zoom = sample["factor"] * rng.uniform(0.7, 1.4)
    if not sample["panoramic"] and rng.random() < 0.3:
        zoom *= 0.4  # small films at the size of a panoramic, which have tooth outlines and exact shapes
    centres = sample.get("centres")
    if centres is not None and len(centres) and rng.random() < focus:
        cx, cy = rng.choice(centres)
        reach = SIZE * 0.35 / zoom
        cx, cy = cx + rng.uniform(-reach, reach), cy + rng.uniform(-reach, reach)
    elif sample["panoramic"]:  # stay around the teeth
        cx, cy = width * rng.uniform(0.2, 0.8), height * rng.uniform(0.35, 0.75)
    else:
        cx, cy = width * rng.uniform(0.15, 0.85), height * rng.uniform(0.15, 0.85)
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), rng.uniform(-15, 15), zoom)
    M[:, 2] += [SIZE / 2 - cx, SIZE / 2 - cy]

    def move(points):
        return np.asarray(points, float) @ M[:, :2].T + M[:, 2]

    # Only the part of the film under the crop is read and warped.
    corners = np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2] @ np.array([[0, SIZE, SIZE, 0], [0, 0, SIZE, SIZE], [1, 1, 1, 1]], float)
    x0, y0 = np.clip(np.floor(corners.min(1)).astype(int) - 2, 0, [width - 1, height - 1])
    x1, y1 = np.clip(np.ceil(corners.max(1)).astype(int) + 3, [x0 + 1, y0 + 1], [width, height])
    local = M.copy()
    local[:, 2] += M[:, :2] @ [x0, y0]
    warped = cv2.warpAffine(np.ascontiguousarray(image[y0:y1, x0:x1]), local, (SIZE, SIZE), flags=cv2.INTER_AREA if zoom < 0.7 else cv2.INTER_LINEAR)
    target, known = np.zeros((N + 1, SIZE, SIZE), np.float32), np.zeros((N + 1, SIZE, SIZE), np.float32)
    for c in sample["labelled"]:
        known[c] = 1
    # Metal and root fillings are never darker than the middle of a film, labelled or not.
    dark = warped < np.median(image[:: max(1, height // 200), :: max(1, width // 200)])
    for c in D.WORK:
        if c not in sample["labelled"]:
            known[c] = dark
    for c, m in sample["certain"].items():
        sure = cv2.warpAffine(m, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR) > 0.5
        target[c][sure] = known[c][sure] = 1
    for c, m in sample["guess"].items():
        chance = cv2.warpAffine(m, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
        target[c][chance > 150] = 1
        known[c] = (chance > 150) | (chance < 25)
    for c, m in sample["maps"].items():
        target[c] = cv2.warpAffine(m, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    for c, points in sample["polygons"]:
        one = np.zeros((SIZE, SIZE), np.uint8)
        cv2.fillPoly(one, [np.round(move(points)).astype(np.int32)], 1)
        if not one.any():
            continue
        if c == D.ROOT:  # thin, and already drawn closely
            pass
        elif c in D.WORK:
            one = snap(one, warped)
        else:  # drawn loosely, so its rim says nothing
            band = max(1, round(np.sqrt(one.sum()) * 0.06))
            k = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
            known[c][(cv2.dilate(one, k) > 0) & (one == 0) & (target[c] == 0)] = 0
            inner = cv2.erode(one, k)
            known[c][(one > 0) & (inner == 0)] = 0
            one = inner if inner.any() else one
        target[c][one > 0] = known[c][one > 0] = 1
    for c, m in sample["doubt"].items():  # looks like one, but nobody drew it
        known[c][(cv2.warpAffine(m, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR) > 25) & (target[c] == 0)] = 0
    for c, box in sample["unsure"]:
        x, y, w, h = box
        spot = np.zeros((SIZE, SIZE), np.uint8)
        cv2.fillConvexPoly(spot, np.round(move([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])).astype(np.int32), 1)
        known[c][spot > 0] = 0
    for c, box in sample["boxes"]:
        x, y, w, h = box
        corners = move([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
        if corners.max(0).min() < 0 or corners.min(0).max() > SIZE:
            continue
        sure, unknown = box_evidence(c, box, image, warped, corners)
        known[c][unknown & (target[c] == 0)] = 0
        target[c][sure] = 1
        known[c][sure] = 1
    out = warped.astype(np.float32) / 255
    # Mirrored, turned and upside-down jaws are still plausible jaws.
    if rng.random() < 0.5 and not sample["panoramic"]:
        turns = rng.randrange(4)
        out, target, known = np.rot90(out, turns), np.rot90(target, turns, (1, 2)), np.rot90(known, turns, (1, 2))
    for axis in (0, 1):
        if rng.random() < 0.5:
            out, target, known = np.flip(out, axis), np.flip(target, axis + 1), np.flip(known, axis + 1)
    # Exposure, sensor and scanner differences.
    out = np.clip(out, 0, 1) ** rng.uniform(0.6, 1.6) * rng.uniform(0.8, 1.2) + rng.uniform(-0.12, 0.12)
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 2.0))
    if rng.random() < 0.4:
        out = out + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0.01, 0.06), out.shape)
    return out.astype(np.float32).copy(), target.copy(), known.copy()


class Crops(torch.utils.data.Dataset):
    def __init__(self, groups, length):
        self.groups, self.length = groups, length  # [(share, samples)]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = random.Random(torch.randint(1 << 40, (1,)).item())
        samples = rng.choices([g for _, g in self.groups], [s for s, _ in self.groups])[0]
        image, target, known = crop(rng.choice(samples), rng)
        return torch.from_numpy((image - MEAN) / STD)[None], torch.from_numpy(target), torch.from_numpy(known)


def loss_of(logits, target, known):
    """Soft-label focal loss (findings cover few pixels) plus Dice, over labelled pixels only."""
    kinds = logits[:, [D.FILLING, D.CROWN, D.IMPLANT]]
    # log(1 - p) of "none of the three" gives the logit of "a restoration of some kind".
    none = F.logsigmoid(-kinds).sum(1, keepdim=True)
    some = torch.log(-torch.expm1(none.clamp(max=-1e-4)))
    logits = torch.cat([logits, some - none], 1)
    chance = logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    weight = torch.ones(N + 1, device=logits.device)
    weight[D.TOOTH] = 0.5
    seen = known.mean((2, 3))
    focal = (bce * ((target - chance).abs() ** 1.5 * 4 + 0.1) * known).mean((2, 3)) * 10 * weight
    p, t = chance * known, target * known
    dice = 1 - (2 * (p * t).sum((2, 3)) + 50) / ((p**2).sum((2, 3)) + (t**2).sum((2, 3)) + 50)
    labelled = (seen > 0.02).float()
    return ((focal + dice) * labelled).sum() / labelled.sum().clamp(min=1)


@torch.no_grad()
def predict(model, image, factor=1.0, flips=True):
    """Probability maps, one per channel, at the image's own resolution."""
    height, width = image.shape
    big = image
    if factor != 1:
        big = cv2.resize(image, (round(width * factor), round(height * factor)), interpolation=cv2.INTER_LINEAR if factor > 1 else cv2.INTER_AREA)
    H, W = big.shape
    pad = np.zeros((-(-H // 32) * 32, -(-W // 32) * 32), np.float32)
    pad[:H, :W] = big / 255.0
    x = torch.from_numpy((pad - MEAN) / STD)[None, None].cuda().expand(-1, 3, -1, -1)
    with torch.autocast("cuda", torch.bfloat16):
        out = model(x).float().sigmoid()
        if flips:
            out = (out + model(x.flip(3)).float().sigmoid().flip(3)) / 2
    out = out[0, :, :H, :W].cpu().numpy()
    return out if factor == 1 else np.stack([cv2.resize(o, (width, height)) for o in out])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stage", choices=("pre", "fine"), required=True)
    parser.add_argument("--init", help="weights from the previous stage")
    parser.add_argument("--encoder", default=ENCODER)
    parser.add_argument("--fold", type=int, default=-1, help="hold out this fifth of the bitewings; -1 trains on all")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    films = {
        "tichy": [s for i, s in enumerate(D.tichy(args.data)) if args.stage == "fine" and i % 5 != args.fold],
        "lesions": list(D.lesions(args.data, "train")),
        "pearl": list(D.pearl(args.data, "train")),
        "denpar": list(D.denpar(args.data, "train")),
        "cluj": list(D.cluj(args.data)),
        "pai": list(D.pai(args.data)),
        "panoradent": list(D.panoradent(args.data, "train")),
        "healthy": [s for s in D.ankara(args.data, "train") if s["healthy"]],
        "ankara": [s for s in D.ankara(args.data, "train") if not s["healthy"] and s.get("centres")],
    }
    share = {"pre": {"lesions": 0.2, "pearl": 0.1, "denpar": 0.15, "cluj": 0.32, "pai": 0.1, "panoradent": 0.13}, "fine": {"tichy": 0.25, "lesions": 0.22, "pearl": 0.06, "denpar": 0.1, "healthy": 0.16, "ankara": 0.08, "cluj": 0.08, "pai": 0.02, "panoradent": 0.03}}[args.stage]
    print({k: len(films[k]) for k in share}, flush=True)
    groups = [(s, films[k]) for k, s in share.items()]
    model = build(args.encoder).cuda().to(memory_format=torch.channels_last)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cuda"))
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998), use_buffers=True)
    loader = torch.utils.data.DataLoader(Crops(groups, args.steps * args.batch), args.batch, num_workers=args.workers, pin_memory=True)
    decoder = [p for n, p in model.named_parameters() if not n.startswith("encoder")]
    optimiser = torch.optim.AdamW([{"params": model.encoder.parameters()}, {"params": decoder}], lr=args.lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, [args.lr * 0.3, args.lr], total_steps=args.steps, pct_start=0.1)
    running = None
    model.train()
    for step, (x, y, known) in enumerate(loader):
        x = x.cuda(non_blocking=True).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(x)
        loss = loss_of(logits.float(), y.cuda(non_blocking=True), known.cuda(non_blocking=True))
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimiser.step()
        schedule.step()
        average.update_parameters(model)
        running = loss.item() if running is None else running * 0.98 + 0.02 * loss.item()
        if step % 500 == 0 or step == args.steps - 1:
            print("step", step, "loss", round(running, 4), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(average.module.state_dict(), args.out)


if __name__ == "__main__":
    main()
