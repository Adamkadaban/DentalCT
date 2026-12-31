"""Moves real cavities onto other teeth, so that the model sees decay in more places and on more clinics' films.

Cavities form on the side of a tooth close to its neighbour, and right at the edge of a filling or crown.
Few films have the second kind outlined. Lost mineral lets more X-rays through, so a cavity is stored as
how far it fades the tooth towards the darkness beside it, with the tooth's surface laid out straight.
Fading another tooth by the same amounts, along its own surface, keeps that film's grain.

  python tools/xray/layers.py --data <folder> --model <checkpoint>   finds teeth and dental work first
  python tools/xray/decay.py --data <folder>                         collects the cavities: decay.npz
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402

MM = 35  # pixels per millimetre at the model's scale; the maps from layers.py have half of that
FINE = 24  # and in the collection
WIDE, DEEP = 4.0, 5.0  # a stored cavity: millimetres to each side along the surface, and into the tooth


def maps_of(folder, name):
    file = Path(folder) / (name.replace("/", "_") + ".png")
    return cv2.imread(str(file)) if file.exists() else None


def outline(layers):
    """The outlines of the teeth: [(points, inward directions)], and what is tooth or dental work."""
    mm = MM / 2
    solid = ((layers[..., 2] > 150) | (layers[..., 1] > 128)).astype(np.uint8)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    height, width = solid.shape
    out = []
    for line in cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        points = line[:, 0].astype(np.float32)
        if len(points) < 8 * mm:
            continue
        k = max(2, round(0.3 * mm))  # directions over about half a millimetre
        along = np.roll(points, -k, 0) - np.roll(points, k, 0)
        along /= np.linalg.norm(along, axis=1, keepdims=True) + 1e-6
        inward = np.stack([-along[:, 1], along[:, 0]], 1)
        probe = np.round(points + inward * 0.5 * mm).astype(int)
        ok = (probe >= 0).all(1) & (probe[:, 0] < width) & (probe[:, 1] < height)
        if solid[probe[ok, 1], probe[ok, 0]].mean() < 0.5:
            inward = -inward
        out.append((points, inward))
    return out, solid


def places(layers, image, rng):
    """[(x, y, number of the outline, number of the point, beside dental work)] and the outlines."""
    mm = MM / 2
    lines, solid = outline(layers)
    metal = layers[..., 1] > 128
    height, width = solid.shape
    # Crowns have air near them and roots have bone, so this tells which end of a tooth is which.
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    air = ((cv2.GaussianBlur(small, (0, 0), 0.3 * mm) < 45) & (solid == 0)).astype(np.uint8)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (round(1.4 * mm), round(1.4 * mm)))
    air = cv2.morphologyEx(air, cv2.MORPH_OPEN, disc).astype(np.float32)  # without the gaps in spongy bone
    air = cv2.boxFilter(air, -1, (round(10 * mm), round(10 * mm)), borderType=cv2.BORDER_CONSTANT) > 0.08
    # The film ends where it does, or where its black or white frame starts.
    frame = np.zeros((height + 2, width + 2), np.uint8)
    frame[1:-1, 1:-1] = (small > 3) & (small < 252)
    room = cv2.distanceTransform(cv2.morphologyEx(frame, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), cv2.DIST_L2, 3)[1:-1, 1:-1] > mm
    out = []
    for which, (points, inward) in enumerate(lines):
        n = len(points)
        gap = np.full(n, 99.0)  # how far away the next tooth is, straight out from the surface
        for step in np.arange(2, round(2.2 * mm)):
            there = np.round(points - inward * step).astype(int)
            index = np.flatnonzero((there >= 0).all(1) & (there[:, 0] < width) & (there[:, 1] < height) & (gap > 90))
            index = index[solid[there[index, 1], there[index, 0]] > 0]
            gap[index] = step / mm

        def look(far):  # what is this many millimetres in from the surface
            x, y = np.clip(np.round(points + inward * far * mm).astype(int), 0, [width - 1, height - 1]).T
            return small[y, x].astype(float), metal[y, x]

        filled = look(0.3)[1]
        x, y = np.clip(points.astype(int), 0, [width - 1, height - 1]).T
        beyond = np.min([look(-far)[0] for far in (0.15, 0.3, 0.45, 0.6)], 0)
        fits = air[y, x] & room[y, x] & (beyond < 0.7 * look(0.5)[0])  # a real edge, much darker outside
        for i in np.flatnonzero((gap < 0.7) & fits)[:: max(1, round(0.3 * mm))]:
            j = (i + rng.integers(-round(1.2 * mm), round(1.2 * mm) + 1)) % n
            if fits[j] and not filled[j] and gap[j] < 2.2:
                out.append((*points[j], which, j, False))
        for turn in (-1, 1):  # where the outline goes from metal to tooth
            for i in np.flatnonzero(filled & ~np.roll(filled, turn) & fits):
                j = (i - turn * round(rng.uniform(0.3, 0.8) * mm)) % n
                if not filled[j]:
                    out.append((*points[j], which, j, True))
    return out, lines


def strip(points, inward, i):
    """The outline around point i, resampled by its length: (points, inward directions), WIDE to each side."""
    mm, n = MM / 2, len(points)
    index = np.arange(i - round(1.6 * WIDE * mm), i + round(1.6 * WIDE * mm) + 1) % n
    p, d = points[index], inward[index]
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    length = np.concatenate([[0], np.cumsum(np.where(step < 3, step, 0))]) / mm  # a film's edge can cut the outline
    length -= length[len(index) // 2]
    at = (np.arange(round(2 * WIDE * FINE)) + 0.5) / FINE - WIDE
    p = np.stack([np.interp(at, length, cv2.GaussianBlur(p[:, k : k + 1], (1, 0), 0, sigmaY=0.15 * mm)[:, 0]) for k in (0, 1)], 1)
    d = np.stack([np.interp(at, length, cv2.GaussianBlur(d[:, k : k + 1], (1, 0), 0, sigmaY=0.4 * mm)[:, 0]) for k in (0, 1)], 1)
    return p.astype(np.float32), (d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def even(edge, into, half):
    """Whether the surface is smooth, like the side of a crown: no corners within `half` millimetres, and
    no dent where two teeth overlap."""
    middle, half = len(into) // 2, round(half * FINE)
    edge, into = (a[max(0, middle - half) : middle + half] for a in (edge, into))
    turn = np.degrees(np.arccos(np.clip((into[1:] * into[:-1]).sum(1), -1, 1)))
    bend = np.degrees(np.arccos(np.clip((into @ into[len(into) // 2]).min(), -1, 1)))
    hollow = float((into[-1] - into[0]) @ (edge[-1] - edge[0])) > 0
    return turn.max() < 7 and bend < (10 if hollow else 65)


def healthy(film, hole, solid):
    """The tooth as it would be without the hole, from what lies beside it. Teeth are built in layers along
    their surface, so it looks mostly sideways."""
    known = ((hole < 0.5) & (solid > 0.5)).astype(np.float32)
    out, done = film.copy(), known.copy()
    for size in (3, 6, 12, 24, 48):
        weight = cv2.GaussianBlur(known, (0, 0), sigmaX=size, sigmaY=size / 5)
        value = cv2.GaussianBlur(known * film, (0, 0), sigmaX=size, sigmaY=size / 5) / np.maximum(weight, 1e-6)
        new = (done < 0.5) & (weight > 0.08)
        out[new] = value[new]
        done[new] = 1
    return out, done > 0.5


def collect(root):
    """Every labelled cavity that reaches the surface and is darker than the tooth around it."""
    kept, names, seen = [], [], 0
    for s in [*D.lesions(root, "train"), *D.tichy(root), *D.dutch(root, "train")]:
        layers = maps_of(Path(root) / "layers", s["name"])
        if layers is None:
            continue
        shapes = [p for c, p in s["polygons"] if c == D.CARIES]
        for x, y, w, h in D.consensus(s["marks"])[0] if "marks" in s else []:
            shapes.append(cv2.ellipse2Poly((round(x + w / 2), round(y + h / 2)), (max(1, round(w / 2)), max(1, round(h / 2))), 0, 0, 360, 15).astype(np.float32))
        lines = outline(layers)[0]
        if not shapes or not lines:
            continue
        film, mm, scale = np.array(s["image"]()), MM / s["factor"], 2 / s["factor"]
        smooth = cv2.GaussianBlur(film, (0, 0), max(0.6, 0.09 * mm)).astype(np.float32)
        every = np.zeros(film.shape, np.uint8)
        for p in shapes:
            cv2.fillPoly(every, [np.round(p).astype(np.int32)], 1)
        full = cv2.resize(layers, film.shape[::-1], interpolation=cv2.INTER_LINEAR)
        for p in shapes:
            seen += 1
            near = [np.linalg.norm(points * scale - p.mean(0), axis=1) for points, _ in lines]
            which = min(range(len(lines)), key=lambda k: near[k].min())
            if near[which].min() > 2.5 * mm:
                continue
            edge, into = strip(*lines[which], int(near[which].argmin()))
            if not even(edge, into, 1.5):
                continue
            depth = ((np.arange(round(DEEP * FINE)) + 0.5) / FINE)[:, None, None] * MM / 2
            at = ((edge[None] + into[None] * depth) * scale).astype(np.float32)
            one = np.zeros(film.shape, np.uint8)
            cv2.fillPoly(one, [np.round(p).astype(np.int32)], 1)

            def cut(a):
                return cv2.remap(a.astype(np.float32), at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderValue=0)

            hole, other, tooth, metal, here = cut(one), cut(every), cut(full[..., 2]) / 255, cut(full[..., 1]) / 255, cut(smooth)
            inside = hole > 0.5
            if inside.sum() < 0.3 * FINE**2 or not inside[: round(0.6 * FINE)].any() or inside[-2:].any() or inside[:, [0, -1]].any():
                continue
            if metal[inside].mean() > 0.3 or np.maximum(tooth, metal)[inside].mean() < 0.75 or inside.any(0).sum() > 4.5 * FINE:
                continue
            wide = cv2.dilate((other > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
            before, sure = healthy(here, wide, np.maximum(tooth, metal) * (metal < 0.4))
            around = np.round(edge * scale - into * scale * 0.7 * MM / 2).astype(int)  # just outside the tooth
            around = around[(around >= 0).all(1) & (around[:, 0] < film.shape[1]) & (around[:, 1] < film.shape[0])]
            dark = float(np.percentile(smooth[around[:, 1], around[:, 0]], 10)) if len(around) else 0.0
            fade = 1 - np.clip((here - dark) / np.maximum(before - dark, 8), 0.03, 1)
            fade[~sure | (metal > 0.4)] = 0
            rim = cv2.GaussianBlur((cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0).astype(np.float32), (0, 0), 2)
            fade = cv2.GaussianBlur(fade, (0, 0), 1.0) * rim
            # Too faint to copy, or a crown that is mostly gone.
            if not 0.08 < fade[inside].mean() < 0.65 or (fade[inside] > 0.85).mean() > 0.15 or sure[inside].mean() < 0.85:
                continue
            shift = len(edge) // 2 - round(np.flatnonzero(inside.any(0)).mean())
            fade, inside = np.roll(fade, shift, 1), np.roll(inside, shift, 1)
            kept.append(np.stack([fade * 255, inside * 255.0]).astype(np.uint8))
            names.append(s["name"])
    print("cavities labelled", seen, "kept", len(kept))
    np.savez_compressed(Path(root) / "decay.npz", cavities=np.stack(kept), names=np.array(names))


def move(image, layers, factor, line, place, cavity, rng):
    """One stored cavity onto a tooth. Gives the film (a copy) and the cavity's outline, or None if it doesn't show."""
    x, y, _, i, beside = place
    grow = rng.uniform(0.6, 1.0) if beside else rng.uniform(0.75, 1.3)
    edge, into = strip(*line, i)
    columns = np.flatnonzero(cavity[1].any(0)) / FINE - WIDE
    if not even(edge, into, max(1.0, grow * np.abs(columns).max())):
        return None
    # For each pixel of the maps nearby: how far along the surface it is, and how deep.
    reach = int((DEEP * grow + 1) * MM / 2)
    x0, y0 = max(0, int(x) - reach), max(0, int(y) - reach)
    x1, y1 = min(layers.shape[1], int(x) + reach), min(layers.shape[0], int(y) + reach)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    spots = np.mgrid[x0:x1, y0:y1].reshape(2, -1).T.astype(np.float32)
    near = ((spots[:, None, 0] - edge[None, ::3, 0]) ** 2 + (spots[:, None, 1] - edge[None, ::3, 1]) ** 2).argmin(1) * 3
    off = spots - edge[near]
    depth = (off * into[near]).sum(1) / (MM / 2)
    along = np.gradient(edge, axis=0)[near]
    along /= np.linalg.norm(along, axis=1, keepdims=True) + 1e-6
    side = (near + 0.5) / FINE - WIDE + np.clip((off * along).sum(1) / (MM / 2), -3 / FINE, 3 / FINE)  # with the part between two samples
    side, depth = (a.reshape(x1 - x0, y1 - y0).T.astype(np.float32) for a in (side, depth))
    # The same for the film's own pixels.
    scale = 2 / factor
    fx0, fy0, fx1, fy1 = round(x0 * scale), round(y0 * scale), min(image.shape[1], round(x1 * scale)), min(image.shape[0], round(y1 * scale))
    shape = (fy1 - fy0, fx1 - fx0)
    if min(shape) < 6:
        return None
    corner = np.float32([[1 / scale, 0, (fx0 + 0.5) / scale - 0.5], [0, 1 / scale, (fy0 + 0.5) / scale - 0.5]])
    here = cv2.warpAffine(layers, corner, shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32) / 255
    corner[:, 2] -= [x0, y0]
    side, depth = (cv2.warpAffine(a, corner, shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) for a in (side, depth))
    fade, hole = (cavity[:, :, ::-1] if rng.random() < 0.5 else cavity).astype(np.float32) / 255
    # Just outside the surface it is as faded as at the surface.
    at = ((side / grow + WIDE) * FINE - 0.5).astype(np.float32), np.maximum(depth / grow * FINE - 0.5, 0).astype(np.float32)
    fade, hole = (cv2.remap(np.ascontiguousarray(a), *at, cv2.INTER_LINEAR, borderValue=0) * (depth > -0.25) for a in (fade, hole))
    part = image[fy0:fy1, fx0:fx1].astype(np.float32)
    mm = MM / factor
    metal, body = here[..., 1], np.maximum(here[..., 2], here[..., 1])
    outside = part[(body < 0.3) & (depth < 0)]
    dark = float(np.percentile(outside, 25)) if outside.size > 20 else float(part.min())
    amount = 1 - (1 - np.clip(fade, 0, 0.97)) ** rng.uniform(0.7, 1.5)
    amount = cv2.GaussianBlur(amount, (0, 0), 0.8) * np.clip((0.6 - metal) / 0.3, 0, 1)
    new = np.where(part > dark, dark + (part - dark) * (1 - amount), part)
    solid = (hole > 0.5) & (body > 0.5) & (metal < 0.5)
    if solid.sum() < 0.12 * mm**2:
        return None
    # The outlines were drawn loosely. How far each pixel fades is known, so the new one can be tight.
    changed = (solid & (amount > 0.35 * np.percentile(amount[solid], 90))).astype(np.uint8)
    k = max(1, round(0.25 * mm))
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    lines = cv2.findContours(changed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not lines:
        return None
    line = max(lines, key=cv2.contourArea)
    inside = cv2.drawContours(np.zeros(shape, np.uint8), [line], -1, 1, -1) > 0
    if inside[[0, -1]].any() or inside[:, [0, -1]].any():
        return None
    grain = float(np.std(part[inside] - cv2.GaussianBlur(part, (0, 0), 1.5)[inside]))
    # Too small to see, or hardly darker than before: that wouldn't teach anything true.
    if inside.sum() < 0.12 * mm**2 or (part - new)[inside].mean() < max(8.0, 0.07 * float(part[inside].mean()), 0.8 * grain):
        return None
    out = np.array(image)
    out[fy0:fy1, fx0:fx1] = np.clip(new, 0, 255).astype(np.uint8)
    return out, line[:, 0].astype(np.float32) + [fx0, fy0]


def load(root, films):
    """The collection, without the cavities of films that aren't trained on: those of bitewings, those of periapicals."""
    kept = np.load(Path(root) / "decay.npz")
    use = np.array([n in films for n in kept["names"]])
    small = np.array(["/" not in n or n.startswith("dutch/") for n in kept["names"]])
    return [kept["cavities"][use & group] for group in (small, ~small) if (use & group).any()]


def add(sample, image, folder, cavities, rng):
    """Up to three cavities in a film: the film, their outlines."""
    layers = maps_of(folder, sample["name"])
    if layers is None:
        return image, []
    rng = np.random.default_rng(rng.randrange(1 << 30))
    options, outlines = places(layers, np.asarray(image), rng)
    beside, between = [p for p in options if p[4]], [p for p in options if not p[4]]
    lines = []
    for _ in range(rng.integers(1, 4)):
        pick = beside if beside and (not between or rng.random() < 0.55) else between
        if not pick:
            break
        place = pick[rng.integers(len(pick))]
        far = 4 * MM / 2  # one cavity to a spot
        beside, between = ([p for p in group if (p[0] - place[0]) ** 2 + (p[1] - place[1]) ** 2 > far**2] for group in (beside, between))
        group = cavities[rng.integers(len(cavities))]
        done = move(image, layers, sample["factor"], outlines[place[2]], place, group[rng.integers(len(group))], rng)
        if done:
            image = done[0]
            lines.append(done[1])
    return image, lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    collect(parser.parse_args().data)
