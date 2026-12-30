"""Score the X-ray model.

cv     cavities on held-out folds of the training bitewings; use this for tuning
teeth  tooth outlines on DenPAR's test split
kinds  every other finding, on films the model hasn't seen; --split val is for tuning
acta   the final test, run on the finished model only. Published numbers must use --maps, which
       scores the page itself: node tools/xray/score_page.cjs <acta dir> <maps dir>
"""

import argparse
import multiprocessing
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
from train import ENCODER, MEAN, SIZE, STD, build, predict  # noqa: E402


def findings(chance, low=0.06, least=25, dip=0.7):
    """Marks in a probability map, strongest first: [(peak, box, centre of the core, pixels)].

    Pixels are added from the strongest down. Two growing marks that meet stay separate when the map
    dips below `dip` of the weaker peak between them, which keeps neighbouring cavities apart.
    Must match regions() in web/xray/image.mjs.
    """
    height, width = chance.shape
    flat = chance.ravel()
    order = np.flatnonzero(flat >= low)
    order = order[np.argsort(-flat[order], kind="stable")]
    owner, marks = {}, []
    root = []

    def find(i):
        while root[i] != i:
            i = root[i]
        return i

    for p in order.tolist():
        y, x = divmod(p, width)
        near = set()
        for b in range(max(0, y - 1), min(height, y + 2)):
            for a in range(max(0, x - 1), min(width, x + 2)):
                i = owner.get(b * width + a)
                if i is not None:
                    near.add(find(i))
        if not near:
            owner[p] = len(marks)
            root.append(len(marks))
            marks.append([float(flat[p]), [p]])
            continue
        near = sorted(near, key=lambda i: (-marks[i][0], i))
        for i in near[1:]:
            if flat[p] >= dip * marks[i][0] or len(marks[i][1]) < least:
                root[i] = near[0]
                marks[near[0]][1] += marks[i][1]
        owner[p] = near[0]
        marks[near[0]][1].append(p)
    out = []
    for i, (peak, pixels) in enumerate(marks):
        if root[i] == i and len(pixels) >= least:
            ys, xs = np.divmod(np.array(pixels), width)
            core = flat[pixels] >= peak * 0.5
            out.append((peak, (xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1), (xs[core].mean(), ys[core].mean()), pixels))
    return sorted(out, key=lambda f: -f[0])


def inside(point, box, margin=0.15):
    x, y, w, h = box
    return x - margin * w <= point[0] <= x + w * (1 + margin) and y - margin * h <= point[1] <= y + h * (1 + margin)


def lesion_scores(results):
    """results: [(findings, agreed lesions, disputed lesions)]. Disputed marks count neither way."""
    rows, total = [], sum(len(sure) for _, sure, _ in results)
    for found, sure, disputed in results:
        taken = set()
        for score, _, centre, _ in found:
            hits = [i for i, b in enumerate(sure) if inside(centre, b)]
            fresh = [i for i in hits if i not in taken]
            if fresh:
                taken.add(fresh[0])
                rows.append((score, 1))
            elif not hits and not any(inside(centre, b) for b in disputed):
                rows.append((score, 0))
    rows.sort(key=lambda r: -r[0])
    hits, misses = np.cumsum([r[1] for r in rows]), np.cumsum([1 - r[1] for r in rows])
    recall, precision = hits / total, hits / (hits + misses)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    print("lesions", total, "| average precision", round(float(np.sum(np.diff(np.concatenate([[0], recall])) * envelope)), 3))
    for rate in (0.25, 0.5, 1, 2):
        ok = np.where(misses / len(results) <= rate)[0]
        if len(ok):
            print("  at", rate, "false marks per image: finds", round(float(recall[ok[-1]]), 3), "with threshold", round(rows[ok[-1]][0], 3))


def dentists(root):
    """Each dentist against the other seven, on the same rules."""
    for who in range(1, 9):
        hit = total = extra = images = 0
        for s in D.tichy(root):
            images += 1
            mine = [(b[0] + b[2] / 2, b[1] + b[3] / 2) for w, b in s["marks"] if w == who]
            sure, disputed = D.consensus([(w, b) for w, b in s["marks"] if w != who])
            total += len(sure)
            hit += sum(any(inside(c, t) for c in mine) for t in sure)
            extra += sum(not any(inside(c, t) for t in sure + disputed) for c in mine)
        print("  dentist", who, "finds", round(hit / total, 3), "with", round(extra / images, 2), "marks per image no one else made")


def load(paths, encoder):
    models = []
    for p in paths:
        model = build(encoder, pretrained=False)
        model.load_state_dict(torch.load(p, map_location="cpu"))
        models.append(model.cuda().eval())
    return models


def ensemble(models, image, factor=1.0):
    return np.mean([predict(m, image, factor) for m in models], axis=0)


@torch.no_grad()
def page_maps(model, image, factor, panoramic, step=SIZE * 3 // 4):
    """What web/xray/worker.js computes: overlapping tiles over the band that holds the teeth."""
    height, width = image.shape
    x0, y0, x1, y1 = [round(f * (height if i % 2 else width)) for i, f in enumerate((0.12, 0.3, 0.88, 0.82))] if panoramic else (0, 0, width, height)
    part = np.ascontiguousarray(image[y0:y1, x0:x1])
    big = cv2.resize(part, (round((x1 - x0) * factor), round((y1 - y0) * factor)), interpolation=cv2.INTER_LINEAR if factor > 1 else cv2.INTER_AREA)
    h, w = big.shape
    H, W = max(SIZE, h), max(SIZE, w)
    pad = np.zeros((H, W), np.float32)
    pad[:h, :w] = big / 255.0
    pad = torch.from_numpy((pad - MEAN) / STD).cuda()

    def starts(n):
        count = -(-(n - SIZE) // step) + 1
        return [round(i * (n - SIZE) / (count - 1)) for i in range(count)] if count > 1 else [0]

    ramp = torch.clamp((torch.minimum(torch.arange(SIZE), SIZE - 1 - torch.arange(SIZE)) + 1) / 64, max=1).cuda()
    ramp = ramp[None] * ramp[:, None]
    total, weight = torch.zeros((len(D.CHANNELS), H, W), device="cuda"), torch.zeros((H, W), device="cuda")
    spots = [(b, a) for b in starts(H) for a in starts(W)]
    for i in range(0, len(spots), 8):
        x = torch.stack([pad[b : b + SIZE, a : a + SIZE] for b, a in spots[i : i + 8]])[:, None].expand(-1, 3, -1, -1)
        with torch.autocast("cuda", torch.bfloat16):
            out = (model(x).float().sigmoid() + model(x.flip(3)).float().sigmoid().flip(3)) / 2
        for (b, a), o in zip(spots[i : i + 8], out):
            total[:, b : b + SIZE, a : a + SIZE] += o * ramp
            weight[b : b + SIZE, a : a + SIZE] += ramp
    small = (total / weight)[:, :h, :w].cpu().numpy()
    maps = np.zeros((len(D.CHANNELS), height, width), np.float32)
    for m, o in zip(maps, small):
        m[y0:y1, x0:x1] = cv2.resize(o, (x1 - x0, y1 - y0))
    return D.settle(maps)


def at_roots(found, chance, tooth, image, factor):
    """Lesion marks that touch a tooth and aren't on the film's white frame. Must match atRoots() in
    web/xray/image.mjs."""
    height, width = image.shape
    g = max(1, int(8 / factor + 0.5))
    h, w = -(-height // g), -(-width // g)
    rows, columns = np.arange(height) // g, np.arange(width) // g
    cell = rows[:, None] * w + columns[None]
    count = np.bincount(cell.ravel(), minlength=h * w)
    teeth = np.bincount(cell.ravel(), (tooth > 0.5).ravel(), minlength=h * w) > 0
    white = (np.bincount(cell.ravel(), image.ravel().astype(float), minlength=h * w) >= 235 * count) & ~teeth
    _, label = cv2.connectedComponents(white.reshape(h, w).astype(np.uint8), connectivity=4)
    rim = np.unique(np.concatenate([label[0], label[-1], label[:, 0], label[:, -1]]))
    frame = np.isin(label, rim[rim > 0]).astype(np.uint8)
    near = cv2.dilate(teeth.reshape(h, w).astype(np.uint8), np.ones((5, 5), np.uint8)).ravel()
    edge = cv2.dilate(frame, np.ones((9, 9), np.uint8)).ravel()
    keep = []
    for f in found:
        pixels = np.array(f[3])
        cells = cell.ravel()[pixels[chance.ravel()[pixels] >= f[0] * 0.5]]
        if near[cells].mean() > 0.05 and edge[cells].mean() < 0.3:
            keep.append(f)
    return keep


def match(job):
    """One film and one kind: [(peak, size, share inside a true one)] for each mark, and for each true
    one, the [(peak, size)] of the marks on it. Sizes are in pixels at the model's scale."""
    chance, boxes, factor, edge, *film = job
    spots, inside_any = [], np.zeros(chance.shape, bool)
    for x, y, w, h in boxes:
        spot = np.zeros(chance.shape, bool)
        spot[max(0, int(y)) : int(np.ceil(y + h)), max(0, int(x)) : int(np.ceil(x + w))] = True
        spots.append(spot)
        inside_any |= spot
    marks, hits = [], [[] for _ in boxes]
    found = findings(chance, least=25 / factor**2)
    if film:
        found = at_roots(found, chance, *film, factor)
    for peak, _, _, pixels in found:
        pixels = np.array(pixels)
        pixels = pixels[chance.ravel()[pixels] >= peak * edge]  # the outline the page draws
        size = len(pixels) * factor**2
        marks.append((peak, size, float(inside_any.ravel()[pixels].mean())))
        for spot, hit in zip(spots, hits):
            inside = spot.ravel()[pixels].sum()
            # On it: mostly inside it, or covering a good part of it (one mark over a whole bridge).
            if inside >= 0.5 * len(pixels) or inside >= 0.3 * spot.sum():
                hit.append((peak, size))
    return marks, hits


def true_boxes(s, kinds):
    boxes = [b for c, b in s["boxes"] if c in kinds]
    for c, p in s["polygons"]:
        if c in kinds:
            (x0, y0), (x1, y1) = p.min(0), p.max(0)
            boxes.append((x0, y0, x1 - x0, y1 - y0))
    return boxes


def score_kinds(model, films, kinds, settings, keep=None):
    """kinds: {name: channels}. settings: {name: (lowest score, smallest size)} as in web/xray/model.mjs.
    A mark is wrong when less than 30% of it is on a true one."""
    jobs, films = {name: [] for name in kinds}, list(films)
    with multiprocessing.get_context("spawn").Pool(8) as pool:
        for s in films:
            maps = page_maps(model, s["image"](), s["factor"], s["panoramic"])
            for name, channels in kinds.items():
                chance = 1 - np.prod([1 - maps[c] for c in channels], axis=0)
                boxes = true_boxes(s, {D.RESTORATION} if name == "restoration" else channels)
                jobs[name].append(pool.apply_async(match, ((chance, boxes, s["factor"], 0.5 if name in ("cavity", "lesion") else 0.7, *((maps[D.TOOTH], np.array(s["image"]())) if name == "lesion" and not s["panoramic"] else ())),)))
        done = {name: [j.get() for j in jobs[name]] for name in kinds}
    if keep is not None:
        keep.append(done)
    for name in kinds:
        score, size = settings[name]
        if films[0]["panoramic"]:
            score = PANORAMIC.get(name, score)
        total = sum(len(hits) for _, hits in done[name])
        found = sum(any(p >= score and s >= size for p, s in hit) for _, hits in done[name] for hit in hits)
        shown = [share for marks, _ in done[name] for p, s, share in marks if p >= score and s >= size]
        wrong = sum(share < 0.3 for share in shown)
        print(f"  {name}: finds {found} of {total} ({found / max(total, 1):.0%}); {len(shown) - wrong} of {len(shown)} marks right; {wrong / len(films):.2f} wrong per film, {len(films)} films", flush=True)


# Lowest score and smallest size shown, chosen on --split val. web/xray/model.mjs uses the same ones.
SETTINGS = {"filling": (0.6, 200), "crown": (0.6, 200), "restoration": (0.6, 200), "root filling": (0.7, 200), "implant": (0.5, 200), "lesion": (0.8, 200), "cavity": (0.35, 50)}
PANORAMIC = {"cavity": 0.5, "lesion": 0.4}  # stricter scores where panoramics need them


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("cv", "teeth", "kinds", "acta"))
    parser.add_argument("--data", required=True)
    parser.add_argument("--models", nargs="+", default=[], help="for cv: one per fold, in fold order")
    parser.add_argument("--split", choices=("val", "test"), default="test", help="for kinds")
    parser.add_argument("--keep", help="for kinds: save every mark here, to choose SETTINGS from")
    parser.add_argument("--maps", help="for acta: score the page's own output instead of a model")
    parser.add_argument("--encoder", default=ENCODER)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--dentists", action="store_true", help="also score each dentist against the rest")
    args = parser.parse_args()
    models = load(args.models, args.encoder)
    if args.what == "cv":
        samples = [(i % 5, s) for i, s in enumerate(D.tichy(args.data)) if i % 5 < len(models)]
        lesion_scores([(findings(D.on_teeth(*predict(models[f], s["image"](), s["factor"])[:2])), *D.consensus(s["marks"])) for f, s in samples])
        if args.dentists:
            dentists(args.data)
    if args.what == "teeth":
        dice = []
        for s in D.denpar(args.data, "test"):
            p, t = ensemble(models, s["image"](), s["factor"])[1] > 0.5, s["maps"][D.TOOTH] > 0.5
            dice.append(2 * (p & t).sum() / (p.sum() + t.sum()))
        print("tooth Dice", round(float(np.mean(dice)), 3), "over", len(dice), "images")
    if args.what == "kinds":
        each = {"filling": [D.FILLING], "crown": [D.CROWN], "root filling": [D.ROOT], "implant": [D.IMPLANT], "lesion": [D.LESION], "cavity": [D.CARIES]}
        val, keep = args.split == "val", []
        print("panoramics" if val else "panoramics from other clinics")
        score_kinds(models[0], D.cluj(args.data, "valid" if val else "test_alte_cabinete/Ext-validation"), each, SETTINGS, keep)
        print("periapicals, root fillings")
        score_kinds(models[0], D.pearl(args.data, args.split), {"root filling": [D.ROOT]}, SETTINGS, keep)
        if not val:
            print("periapicals, other findings")
            score_kinds(models[0], D.lesions(args.data, "test"), {"restoration": [D.FILLING, D.CROWN, D.IMPLANT], "lesion": [D.LESION], "cavity": [D.CARIES]}, SETTINGS, keep)
        if args.keep:
            Path(args.keep).write_bytes(pickle.dumps(keep))
    if args.what == "acta":
        flagged, stages, dice, results = [], [], [], []
        for s in D.acta(args.data):
            if args.maps:  # what the page itself produced, from score_page.cjs
                chance = np.fromfile(Path(args.maps) / (s["name"] + ".u8"), np.uint8).reshape(s["image"]().shape) / 255.0
            else:
                chance = D.on_teeth(*ensemble(models, s["image"](), s["factor"])[:2])
            found = findings(chance)
            # Regions of touching teeth overlap, so each mark goes to one surface only: the region
            # holding its centre, or the one whose middle is closest when two do.
            marked = set()
            for score, _, (x, y), _ in found:
                near = [(abs(x - (x1 + x2) / 2), i) for i, (_, (x1, y1, x2, y2), _) in enumerate(s["surfaces"]) if x1 <= x <= x2 and y1 <= y <= y2]
                if near and score >= args.threshold:
                    marked.add(min(near)[1])
            flagged += [i in marked for i in range(len(s["surfaces"]))]
            stages += [stage for _, _, stage in s["surfaces"]]
            count, _, stats, _ = cv2.connectedComponentsWithStats(s["mask"].astype(np.uint8))
            results.append((found, [stats[i, :4] for i in range(1, count) if stats[i, 4] > 15], []))
            if s["mask"].any():
                p = chance > args.threshold
                dice.append(2 * (p & s["mask"]).sum() / (p.sum() + s["mask"].sum()))
        flagged, stages = np.array(flagged), np.array(stages)
        for i, name in enumerate(("sound", "enamel", "outer dentin", "inner dentin")):
            print("  marked", int(flagged[stages == i].sum()), "of", int((stages == i).sum()), name)
        lesion_scores(results)
        print("outline Dice", round(float(np.mean(dice)), 3))


if __name__ == "__main__":
    main()
