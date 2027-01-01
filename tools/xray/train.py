"""Train the X-ray model: cavities, teeth, fillings, crowns, root canal fillings, implants, lesions.

Stage "pre" learns from every set at once and "fine" then shifts the weight to small films; "once" does
both in one go, or teaches new films to a finished model (--init with --still). "pano" is for
panoramics. Channels a set doesn't label are left out of the loss.
Needs about 5 GB of graphics memory with four crops per pass.
"""

import argparse
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import decay  # noqa: E402
from photo import photo  # noqa: E402

SIZE = 640
MEAN, STD = 0.45, 0.25
ENCODER = "tu-tf_efficientnetv2_s.in21k_ft_in1k"  # Apache-2.0
N = len(D.CHANNELS)
cv2.setNumThreads(0)


def grown(state, classes=N):
    """A checkpoint from before there were this many kinds: the new ones start out silent."""
    weight, bias = state["segmentation_head.0.weight"], state["segmentation_head.0.bias"]
    more = classes - len(bias)
    if more <= 0:
        return state
    return {**state, "segmentation_head.0.weight": torch.cat([weight, weight.new_zeros(more, *weight.shape[1:])]), "segmentation_head.0.bias": torch.cat([bias, bias.new_full((more,), -6.0)])}


def build(encoder=ENCODER, pretrained=True, classes=N):
    return smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=classes, decoder_channels=(256, 128, 64, 32, 16))


def box_evidence(channel, box, image, warped, corners, tooth=None):
    """What a box says about each pixel of the crop: (surely inside, unknown) masks.
    tooth: where an earlier model saw teeth, if there is a map of that. An impacted tooth or a leftover
    root is what is tooth inside its box.

    A filling's box also holds tooth and air. Three-level Otsu sorts its pixels: the brightest are the
    filling, the darkest aren't, the rest are left out. A lesion fills the middle of its box.
    """
    inside = np.zeros(warped.shape, np.uint8)
    cv2.fillConvexPoly(inside, np.round(corners).astype(np.int32), 1)
    inside = inside > 0
    if channel in D.WHOLE and tooth is not None and (tooth & inside).sum() > 0.15 * inside.sum():
        return tooth & inside, inside & ~tooth
    if channel in (D.CARIES, D.LESION, *D.WHOLE):
        core, middle = np.zeros(warped.shape, np.uint8), corners.mean(0)
        a, b = np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[1])
        angle = np.degrees(np.arctan2(*(corners[1] - corners[0])[::-1]))
        share = {D.CARIES: 1.0, D.LESION: 0.85}.get(channel, 0.7)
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


def lift(target, known, most):
    """Counts the pixels of small cavities more, up to `most` times: they are the ones that get missed."""
    count, label, stats, _ = cv2.connectedComponentsWithStats((target > 0.3).astype(np.uint8))
    for i in range(1, count):
        known[label == i] *= np.clip(60 / np.sqrt(stats[i, 4]), 1, most)  # 60 pixels are 1.7 mm


def crop(sample, rng, focus=0.65, drawn=None, small=1.0, clear=0, weak=1.0):
    """Random affine crop: image, targets and known-pixel masks for the N channels + restoration.
    drawn: (share of the small films to put cavities in, folder with their layers, the cavities).
    clear: above this score, an earlier model's cavities count as real on films without cavity labels.
    weak: how much it counts as healthy when nothing was marked on a set that leaves out many findings."""
    image = sample["image"]()
    if not sample["panoramic"]:
        if drawn and rng.random() < drawn[0]:
            image, lines = decay.add(sample, image, *drawn[1:], rng)
            if lines:
                sample = {**sample, "polygons": sample["polygons"] + [(D.CARIES, p) for p in lines], "centres": [p.mean(0) for p in lines]}
                focus = 0.9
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
    part = np.ascontiguousarray(image[y0:y1, x0:x1])
    if zoom < 0.85:  # warpAffine doesn't average when it shrinks, and a small cavity could fall between its samples
        part = cv2.GaussianBlur(part, (0, 0), 0.4 / zoom)
    warped = cv2.warpAffine(part, local, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    target, known = np.zeros((N + 1, SIZE, SIZE), np.float32), np.zeros((N + 1, SIZE, SIZE), np.float32)
    for c in sample["labelled"]:
        known[c] = 1
    if not sample["thorough"]:
        for c in sample["labelled"] - set(D.WHOLE):
            known[c] = weak
    # Metal and root fillings are never darker than the middle of a film, labelled or not.
    dark = warped < np.median(image[:: max(1, height // 200), :: max(1, width // 200)])
    for c in D.WORK:
        if c not in sample["labelled"]:
            known[c] = dark
    if drawn and not sample["panoramic"] and D.CARIES not in sample["labelled"]:
        layers = decay.maps_of(drawn[1], sample["name"])
        if layers is not None:  # a tooth on which an earlier model saw nothing at all is healthy
            seen = cv2.dilate(layers[..., 0], np.ones((9, 9), np.uint8))
            sound = ((layers[..., 2] > 200) & (seen < 13)).astype(np.float32)
            half = np.diag([2 / sample["factor"]] * 2 + [1.0])
            to_crop = (np.vstack([M, [0, 0, 1]]) @ half)[:2]
            known[D.CARIES] = cv2.warpAffine(sound, to_crop, (SIZE, SIZE), flags=cv2.INTER_LINEAR) > 0.5
            if clear:
                sure = cv2.warpAffine(layers[..., 0], to_crop, (SIZE, SIZE), flags=cv2.INTER_LINEAR) > clear * 255
                target[D.CARIES][sure] = known[D.CARIES][sure] = 1
    for c, m in sample["certain"].items():
        sure = cv2.warpAffine(m, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR) > 0.5
        target[c][sure] = known[c][sure] = 1
    for c, m in sample["guess"].items():
        chance = cv2.warpAffine(m, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
        target[c][chance > 150] = 1
        known[c] = (chance > 150) | (chance < 10)  # nobody outlined it, so most of the film stays unknown
    for c, m in sample["maps"].items():
        target[c] = cv2.warpAffine(m.astype(np.float32), M, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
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
        if c == D.RESTORATION:  # which kind it is wasn't said, so that isn't taught either
            around = cv2.dilate(one, np.ones((9, 9), np.uint8)) > 0
            for kind in (D.FILLING, D.CROWN, D.IMPLANT):
                known[kind][around] = 0
    for c, m in sample["doubt"].items():  # looks like one, but nobody drew it
        known[c][(cv2.warpAffine(m, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR) > 25) & (target[c] == 0)] = 0
    for c, box in sample["unsure"]:
        x, y, w, h = box
        spot = np.zeros((SIZE, SIZE), np.uint8)
        cv2.fillConvexPoly(spot, np.round(move([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])).astype(np.int32), 1)
        known[c][spot > 0] = 0
    tooth = None
    if sample["seen"] and any(c in D.WHOLE for c, _ in sample["boxes"]):
        layer = cv2.imread(sample["seen"])[..., 2]
        scale = layer.shape[1] / width
        tooth = cv2.warpAffine(layer, (np.vstack([M, [0, 0, 1]]) @ np.diag([1 / scale, 1 / scale, 1.0]))[:2], (SIZE, SIZE), flags=cv2.INTER_LINEAR) > 140
    for c, box in sample["boxes"]:
        x, y, w, h = box
        corners = move([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
        if corners.max(0).min() < 0 or corners.min(0).max() > SIZE:
            continue
        sure, unknown = box_evidence(c, box, image, warped, corners, tooth)
        known[c][unknown & (target[c] == 0)] = 0
        target[c][sure] = 1
        known[c][sure] = 1
    if small > 1:
        lift(target[D.CARIES], known[D.CARIES], small)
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


@torch.no_grad()
def restyle(x, share):
    """Global intensity non-linear augmentation (Ouyang et al. 2022): passes some images through a small
    random network, so that the model learns shapes and not one scanner's look. x: B x 1 x H x W."""
    pick = torch.rand(len(x), device=x.device) < share
    n = int(pick.sum())
    if not n:
        return x
    y = x[pick].transpose(0, 1)  # images as channels of one grouped convolution
    width = 2
    for layer in range(4):
        into, out = (1 if layer == 0 else width), (1 if layer == 3 else width)
        k = 1 if torch.rand(1).item() < 0.5 else 3
        kernel = torch.randn(n * out, into, k, k, device=x.device)
        y = F.conv2d(y, kernel, torch.randn(n * out, device=x.device) * 0.5, padding=k // 2, groups=n)
        if layer < 3:
            y = F.leaky_relu(y, 0.2)
    y, old = y.transpose(0, 1), x[pick]
    y = (y - y.mean((2, 3), keepdim=True)) / (y.std((2, 3), keepdim=True) + 1e-4) * old.std((2, 3), keepdim=True) + old.mean((2, 3), keepdim=True)
    mix = torch.rand(n, 1, 1, 1, device=x.device)
    x = x.clone()
    x[pick] = mix * old + (1 - mix) * y
    return x


class Crops(torch.utils.data.Dataset):
    def __init__(self, groups, length, **options):
        self.groups, self.length, self.options = groups, length, options  # [(share, samples)]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = random.Random(torch.randint(1 << 40, (1,)).item())
        samples = rng.choices([g for _, g in self.groups], [s for s, _ in self.groups])[0]
        image, target, known = crop(rng.choice(samples), rng, **self.options)
        # As bytes: a batch waits in memory several times over, and there are 16 maps to every picture.
        return torch.from_numpy((image - MEAN) / STD)[None], *(torch.from_numpy(np.round(a * k).astype(np.uint8)) for a, k in ((target, 255), (known, 64)))


def loss_of(logits, target, known, count=None):
    """Soft-label focal loss (findings cover few pixels) plus Dice, over labelled pixels only.
    count: labelled channels in the whole batch, when this is only a part of it."""
    kinds = logits[:, [D.FILLING, D.CROWN, D.IMPLANT]]
    # The logit of "a restoration of some kind" is the log of the summed odds of every non-empty combination.
    a, b, c = kinds.unbind(1)
    some = torch.logsumexp(torch.stack([a, b, c, a + b, a + c, b + c, a + b + c]), 0)
    logits = torch.cat([logits, some[:, None]], 1)
    chance = logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    weight = torch.ones(N + 1, device=logits.device)
    weight[D.TOOTH] = 0.5
    seen = known.mean((2, 3))
    focal = (bce * ((target - chance).abs() ** 1.5 * 4 + 0.1) * known).mean((2, 3)) * 10 * weight
    p, t = chance * known, target * known
    dice = 1 - (2 * (p * t).sum((2, 3)) + 50) / ((p**2).sum((2, 3)) + (t**2).sum((2, 3)) + 50)
    labelled = (seen > 0.02).float()
    return ((focal + dice) * labelled).sum() / (labelled.sum() if count is None else count).clamp(min=1)


@torch.no_grad()
def taught(teachers, x, blind=()):
    """What several finished models together make of these crops, and for which kinds they know.
    teachers: [(model, size, kinds)], because each reads the teeth at the size it does best. blind: kinds
    they are no good at."""
    chance = 0
    for model, size, _ in teachers:
        view = x if size == 1 else F.interpolate(x, scale_factor=size, mode="bilinear")
        with torch.autocast("cuda", torch.bfloat16):
            view = model(view).float().sigmoid()
        chance = chance + (view if size == 1 else F.interpolate(view, x.shape[-2:], mode="bilinear", antialias=True))
    chance = chance / len(teachers)
    some = 1 - (1 - chance[:, [D.FILLING, D.CROWN, D.IMPLANT]]).prod(1, keepdim=True)
    knows = torch.arange(N + 1, device=x.device) < min(kinds for *_, kinds in teachers)
    knows[N] = True
    knows[list(blind)] = False
    return torch.cat([chance, some], 1), knows[None, :, None, None]


def filled(target, known, view, knows, share):
    """Labels where somebody looked, and the teachers' view everywhere else: (targets, how much they count).
    share: how much their view counts where there is a label."""
    labelled = known == 1
    mixed = torch.where(labelled & knows, (1 - share) * target + share * view, target)
    return torch.where(labelled | ~knows, mixed, view), torch.where(knows, 1.0, known)


def allowed(duty):
    """The share of the time the GPU may be busy: a number, or a file that holds one and may change."""
    try:
        return float(duty)
    except ValueError:
        return float(Path(duty).read_text() or 1) if Path(duty).exists() else 1.0


def rest(began, duty):
    """Leaves the GPU to other programs for part of the time."""
    share = allowed(duty)
    if 0 < share < 1:
        torch.cuda.synchronize()
        time.sleep(min(5, (time.monotonic() - began) * (1 / share - 1)))


def leave(duty, move=lambda device: None, least=0):
    """At a share of 0, hands the graphics memory back and waits until there is room again."""
    if allowed(duty) > 0 and not least:
        return
    move("cpu")
    torch.cuda.empty_cache()
    time.sleep(least)
    while allowed(duty) <= 0:
        time.sleep(2)
    move("cuda")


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
    parser.add_argument("--stage", choices=("pre", "fine", "once", "pano"), required=True)
    parser.add_argument("--init", help="weights from the previous stage")
    parser.add_argument("--encoder", default=ENCODER)
    parser.add_argument("--fold", type=int, default=-1, help="hold out this fifth of the bitewings; -1 trains on all")
    parser.add_argument("--hold", type=int, nargs="*", default=[], help="hold out these fifths together, for experiments")
    parser.add_argument("--drop", nargs="*", default=[], help="leave these sets out, to test on a clinic the model has never seen")
    parser.add_argument("--share", nargs="*", default=[], help="how often a set comes up, where the stage's own plan should change: mdopg=0.06")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--micro", type=int, default=4, help="crops per pass; less needs less graphics memory")
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--restyle", type=float, default=0.0, help="share of crops given a random look")
    parser.add_argument("--decay", type=float, default=0.0, help="share of small films that get cavities from other films; needs layers.py and decay.py")
    parser.add_argument("--layers", default="layers", help="folder with the maps from layers.py, inside --data")
    parser.add_argument("--clear", type=float, default=0.0, help="learn from that model's cavities above this score, on films without cavity labels")
    parser.add_argument("--small", type=float, default=1.0, help="how much more the smallest cavities may count")
    parser.add_argument("--teachers", nargs="*", default=[], help="finished models that fill in what nobody labelled, as checkpoint=encoder or checkpoint=encoder@size, if they should read the teeth larger")
    parser.add_argument("--teach", type=float, default=0.3, help="how much their view counts where there is a label")
    parser.add_argument("--weak", type=float, default=1.0, help="how much it counts as healthy when nothing was marked on a set that leaves out many findings; below 1, teachers fill it in")
    parser.add_argument("--still", action="store_true", help="keep the normalisation of --init, for teaching a finished model: with a few crops per pass, theirs would change much of what it sees")
    parser.add_argument("--duty", default="1", help="share of the time the GPU may be busy, or a file that holds it and may change")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    films = {
        "tichy": [s for i, s in enumerate(D.tichy(args.data)) if args.stage != "pre" and i % 5 != args.fold and i % 5 not in args.hold],
        "dutch": list(D.dutch(args.data, "train")),
        "lesions": list(D.lesions(args.data, "train")),
        "sound": [s for s in D.dentiro(args.data, "train") if s["healthy"]],
        "decayed": [s for s in D.dentiro(args.data, "train") if not s["healthy"] and s["guess"]],
        "direct": list(D.direct(args.data)),
        "pearl": list(D.pearl(args.data, "train")),
        "denpar": list(D.denpar(args.data, "train")),
        "cluj": list(D.cluj(args.data)),
        "pai": list(D.pai(args.data)),
        "panoradent": list(D.panoradent(args.data, "train")),
        "mopg7": list(D.mopg7(args.data)),
        "hybrid": list(D.hybrid(args.data)),
        "mdopg": list(D.mdopg(args.data)),
        "baskent": list(D.baskent(args.data)),
        "sts": list(D.sts(args.data)),
        "unmarked": list(D.unmarked(args.data)),
        "healthy": [s for s in D.ankara(args.data, "train") if s["healthy"]],
        "ankara": [s for s in D.ankara(args.data, "train") if not s["healthy"] and s.get("centres")],
    }
    films = {k: [s for s in v if s["name"] not in D.shared(args.data)] for k, v in films.items()}
    share = {"pre": {"lesions": 0.2, "pearl": 0.1, "denpar": 0.15, "cluj": 0.32, "pai": 0.1, "panoradent": 0.13}, "fine": {"tichy": 0.25, "lesions": 0.22, "pearl": 0.06, "denpar": 0.1, "healthy": 0.16, "ankara": 0.08, "cluj": 0.08, "pai": 0.02, "panoradent": 0.03}, "once": {"tichy": 0.17, "dutch": 0.24, "lesions": 0.16, "sound": 0.06, "decayed": 0.03, "pearl": 0.05, "denpar": 0.07, "healthy": 0.08, "ankara": 0.05, "cluj": 0.05, "mopg7": 0.02, "pai": 0.01, "panoradent": 0.01}, "pano": {"cluj": 0.26, "mopg7": 0.24, "hybrid": 0.12, "pai": 0.1, "panoradent": 0.1, "denpar": 0.09, "lesions": 0.09}}[args.stage]
    share |= {k: float(v) for k, v in (one.split("=") for one in args.share)}
    share = {k: v for k, v in share.items() if v and k not in args.drop}
    print({k: len(films[k]) for k in share}, flush=True)
    groups = [(s, films[k]) for k, s in share.items()]
    drawn = (args.decay, Path(args.data) / args.layers, decay.load(args.data, {s["name"] for _, group in groups for s in group})) if args.decay else None
    model = build(args.encoder).cuda().to(memory_format=torch.channels_last)
    if args.init:
        model.load_state_dict(grown(torch.load(args.init, map_location="cuda")))
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998), use_buffers=True)
    decoder = [p for n, p in model.named_parameters() if not n.startswith("encoder")]
    optimiser = torch.optim.AdamW([{"params": model.encoder.parameters()}, {"params": decoder}], lr=args.lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, [args.lr * 0.3, args.lr], total_steps=args.steps, pct_start=0.1)
    # A run that was stopped goes on where it last saved.
    saved, start = Path(f"{args.out}.part"), 0
    saved.parent.mkdir(parents=True, exist_ok=True)
    if saved.exists():
        state = torch.load(saved, map_location="cpu")
        start = state.pop("step")
        for name, part in (("model", model), ("average", average), ("optimiser", optimiser), ("schedule", schedule)):
            part.load_state_dict(state.pop(name))
        torch.manual_seed(args.seed + start)
        print("going on from step", start, flush=True)
    loader = torch.utils.data.DataLoader(Crops(groups, (args.steps - start) * args.batch, drawn=drawn, small=args.small, clear=args.clear, weak=args.weak), args.batch, num_workers=args.workers, pin_memory=True)
    teachers = []
    for path, encoder in (one.rsplit("=", 1) for one in args.teachers):
        encoder, size = (encoder + "@1").split("@")[:2]
        state = torch.load(path, map_location="cuda")
        teachers.append((build(encoder, pretrained=False).cuda().to(memory_format=torch.channels_last).eval(), float(size), len(state["segmentation_head.0.bias"])))
        teachers[-1][0].load_state_dict(grown(state))
    running = None
    model.train()
    if args.still:
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()

    def move(device):
        for m in (model, average, *(m for m, *_ in teachers)):
            m.to(device)
        for state in optimiser.state.values():
            state.update({k: v.to(device) for k, v in state.items() if k != "step" and torch.is_tensor(v)})

    def learn(x, y, known):
        """Gradients of one batch, a few crops at a time."""
        optimiser.zero_grad(set_to_none=True)
        count, total = (known.float().mean((2, 3)) / 64 > 0.02).sum().cuda(), 0.0
        for i in range(0, len(x), args.micro):
            began = time.monotonic()
            part = [v[i : i + args.micro].cuda(non_blocking=True).float() / k for v, k in ((x, 1), (y, 255), (known, 64))]
            crops = restyle(part[0], args.restyle).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", torch.bfloat16):
                logits = model(crops).float()
            if teachers:
                loss = loss_of(logits, *filled(*part[1:], *taught(teachers, crops, {D.TOOTH} if args.stage == "pano" else ()), args.teach), torch.tensor(len(x) * (N + 1)))
            else:
                loss = loss_of(logits, *part[1:], count)
            loss.backward()
            total += loss.item()
            rest(began, args.duty)
        return total

    for step, batch in enumerate(loader, start):
        loss = None
        while loss is None:
            try:
                loss = learn(*batch)
            except torch.cuda.OutOfMemoryError:  # another program needed it
                optimiser.zero_grad(set_to_none=True)
            if loss is None:
                print("step", step, "no graphics memory left, waiting", flush=True)
                leave(args.duty, move, least=20)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimiser.step()
        schedule.step()
        average.update_parameters(model)
        running = loss if running is None else running * 0.98 + 0.02 * loss
        if step % 500 == 0 or step == args.steps - 1:
            print("step", step, "loss", round(running, 4), flush=True)
        if step % 500 == 499:
            torch.save({"step": step + 1, "model": model.state_dict(), "average": average.state_dict(), "optimiser": optimiser.state_dict(), "schedule": schedule.state_dict()}, f"{saved}.new")
            Path(f"{saved}.new").replace(saved)
        leave(args.duty, move)
    torch.save(average.module.state_dict(), args.out)
    saved.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
