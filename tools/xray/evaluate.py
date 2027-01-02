"""Score the X-ray model.

cv     cavities on held-out folds of the training bitewings; use this for tuning
teeth  tooth outlines on DenPAR's test split
kinds  every other finding, on films the model hasn't seen; --split val is for tuning
page   what the page itself draws on films it hasn't seen: every published number comes from here. Run it
       on finished models only, because acta, ankara, pearl, dentiro, cluj, mopg7 and dentex are the final
       tests:
         python tools/xray/evaluate.py files --data <folder> --page <marks>
         node tools/xray/score_page.cjs <marks>
         python tools/xray/evaluate.py page --data <folder> --page <marks>
"""

import argparse
import json
import multiprocessing
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
from train import ENCODER, MEAN, SIZE, STD, build, grown, predict  # noqa: E402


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
            elif hits or not any(inside(centre, b) for b in disputed):  # a second mark on the same one is an extra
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
        model.load_state_dict(grown(torch.load(p, map_location="cpu")))
        models.append(model.cuda().eval())
    return models


def ensemble(models, image, factor=1.0):
    return np.mean([predict(m, image, factor) for m in models], axis=0)


@torch.no_grad()
def page_maps(model, image, factor, panoramic, step=SIZE * 3 // 4):
    """What web/xray/worker.js computes: overlapping tiles over the part inside the margins, of a panoramic only
    over the band that holds the teeth. factor: for the whole picture. A whole panoramic's margins don't count, so
    its teeth are read larger if it has any; a small film that is within 15% of a whole one is read as one."""
    height, width = image.shape
    left, top, right, bottom = D.content(image)
    usual = D.WIDTH / max(right - left, bottom - top)
    factor = factor * width / (right - left) if panoramic else usual if abs(np.log2(factor / usual)) < 0.2 else factor
    x0, y0, x1, y1 = [round(top + f * (bottom - top) if i % 2 else left + f * (right - left)) for i, f in enumerate((0.152, 0.22, 0.848, 0.88))] if panoramic else (left, top, right, bottom)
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
    found = findings(chance, least=25 / factor**2)
    if film:
        found = at_roots(found, chance, *film, factor)
    drawn = [(peak, np.array(pixels)) for peak, _, _, pixels in found]
    drawn = [(peak, pixels[chance.ravel()[pixels] >= peak * edge]) for peak, pixels in drawn]  # about the outline the page draws
    return match_pixels([(peak, len(pixels) * factor**2, pixels) for peak, pixels in drawn], boxes, chance.shape, one=edge == 0.5)


def match_pixels(drawn, boxes, shape, one):
    """drawn: [(peak, size, pixels)]. one: cavities and lesions get one mark each, and extra marks on the
    same one are wrong."""
    spots, inside_any = [], np.zeros(shape, bool)
    for x, y, w, h in boxes:
        spot = np.zeros(shape, bool)
        spot[max(0, int(y)) : int(np.ceil(y + h)), max(0, int(x)) : int(np.ceil(x + w))] = True
        spots.append(spot)
        inside_any |= spot
    marks, hits, claims = [], [[] for _ in boxes], []
    for peak, size, pixels in drawn:
        marks.append((peak, size, float(inside_any.ravel()[pixels].mean())))
        claims.append([])
        for i, (spot, hit) in enumerate(zip(spots, hits)):
            inside = spot.ravel()[pixels].sum()
            # On it: mostly inside it, or covering a good part of it (one mark over a whole bridge).
            if inside >= 0.5 * len(pixels) or inside >= 0.3 * spot.sum():
                hit.append((peak, size))
                claims[-1].append((inside / max(len(pixels) + spot.sum() - inside, 1), i))
    if one:
        marks, hits = one_each(marks, claims, len(boxes))
    return marks, hits


def one_each(marks, claims, count):
    """marks: [(peak, size, share)], strongest first. claims: for each mark, [(overlap, true one)]."""
    hits, out = [[] for _ in range(count)], []
    for (peak, size, share), claim in zip(marks, claims):
        free = [i for _, i in sorted(claim, reverse=True) if not hits[i]]
        if free:
            hits[free[0]].append((peak, size))
            share = max(share, 0.3)
        elif claim:
            share = 0.0
        out.append((peak, size, share))
    return out, hits


def true_boxes(s, kinds):
    boxes = [b for c, b in s["boxes"] if c in kinds]
    for c, p in s["polygons"]:
        if c in kinds:
            (x0, y0), (x1, y1) = p.min(0), p.max(0)
            boxes.append((x0, y0, x1 - x0, y1 - y0))
    return [b for b in boxes if b[2] > 0 and b[3] > 0]


def drawn_marks(file, kind, shape, least=0, size=0):
    """The page's own marks of one kind, from score_page.cjs, like findings() gives them."""
    out = []
    for mark in json.loads(Path(file).read_text())["marks"]:
        if mark["kind"] != kind or mark["peak"] < least or mark["size"] < size:
            continue
        curves = [np.round(np.array(curve) - 0.5).astype(np.int32) for curve in mark["curves"]]
        corner = np.min([c.min(0) for c in curves], 0)
        inside = np.zeros((np.max([c.max(0) for c in curves], 0) - corner + 1)[::-1], np.uint8)
        turns = [cv2.contourArea(np.array(curve, np.float32), oriented=True) for curve in mark["curves"]]
        for curve, turn in zip(curves, turns):  # the first is an outer one, and holes run the other way round
            cv2.fillPoly(inside, [curve - corner], int(turn * turns[0] > 0))
        ys, xs = (v + c for v, c in zip(np.nonzero(inside), corner[::-1]))
        on = (xs >= 0) & (ys >= 0) & (xs < shape[1]) & (ys < shape[0])
        xs, ys = xs[on], ys[on]
        if len(xs):
            out.append((mark["peak"], (xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1), (xs.mean(), ys.mean()), ys * shape[1] + xs))
    return sorted(out, key=lambda f: -f[0])


PAGE = {  # the sets that are scored on the page, and what is labelled in them
    "acta": D.acta,
    "ankara": lambda root: D.ankara(root, "test"),
    "pearl": lambda root: D.pearl(root, "test"),
    "dentiro": lambda root: D.dentiro(root, "test"),
    "lesions": lambda root: D.lesions(root, "test"),
    "mmdental": D.mmdental,
    "dutch": lambda root: D.dutch(root, "all"),
    "cluj": lambda root: D.cluj(root, "test_alte_cabinete/Ext-validation"),
    "mopg7": lambda root: D.mopg7(root, "test"),
    "dentex": D.dentex,
}


def page_files(root, folder):
    """A list of films per set and which kind they are, for score_page.cjs."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    for name, films in PAGE.items():
        films = list(films(root))
        paths = [str(Path(root).resolve() / "acta/1_Bitewings" / s["name"]) if name == "acta" else str(Path(s["image"].args[0]).resolve()) for s in films]
        (Path(folder) / (name + ".txt")).write_text("".join(f"{p}\t{'panoramic' if s['panoramic'] else 'small'}\n" for p, s in zip(paths, films)))
        print(name, len(paths))


def page_scores(root, folder, threshold):
    """Counts marks by the settings of the page: found, right and wrong."""
    kinds = {"cavity": "caries", "lesion": "lesion", "filling": "filling", "crown": "crown", "root filling": "root_filling", "implant": "implant", "impacted": "impacted", "stump": "stump"}

    def marks(name, i, s, *which):
        shape = s["image"]().shape if name == "acta" else s["size"][::-1]
        out = []
        for kind in which:
            least, size = PANORAMIC.get(kind, SETTINGS[kind]) if s["panoramic"] else SETTINGS[kind]
            if kind == "cavity" and not s["panoramic"]:
                least = threshold
            out += drawn_marks(Path(folder) / name / f"{i}.json", kinds[kind], shape, least, size)
        return sorted(out, key=lambda m: -m[0])

    def count(name, films, labels, *which):
        found = total = shown = wrong = 0
        for i, s in films:
            boxes = true_boxes(s, labels)
            drawn = marks(name, i, s, *which)
            every, hits = match_pixels([(p, 0, px) for p, _, _, px in drawn], boxes, s["size"][::-1], one=which[0] in ("cavity", "lesion"))
            total, found = total + len(boxes), found + sum(bool(h) for h in hits)
            shown, wrong = shown + len(every), wrong + sum(share < 0.3 for _, _, share in every)
        print(f"  {name}, {which[0]}: finds {found} of {total} ({found / max(total, 1):.0%}); {shown - wrong} of {shown} marks right; {wrong / len(films):.2f} wrong per film, {len(films)} films", flush=True)

    ready = {name: list(enumerate(films(root))) for name, films in PAGE.items() if (Path(folder) / name).exists()}
    flagged, stages = [], []
    for i, s in ready.get("acta", []):
        # Regions of touching teeth overlap, so each mark goes to one surface only: the region
        # holding its centre, or the one whose middle is closest when two do.
        on = set()
        for _, _, (x, y), _ in marks("acta", i, s, "cavity"):
            near = [(abs(x - (x1 + x2) / 2), k) for k, (_, (x1, y1, x2, y2), _) in enumerate(s["surfaces"]) if x1 <= x <= x2 and y1 <= y <= y2]
            if near:
                on.add(min(near)[1])
        flagged += [k in on for k in range(len(s["surfaces"]))]
        stages += [stage for _, _, stage in s["surfaces"]]
    for i, name in enumerate(("sound", "enamel", "outer dentin", "inner dentin") if stages else ()):
        print("  acta: marked", int(np.array(flagged)[np.array(stages) == i].sum()), "of", stages.count(i), name)
    for name, kind in (("ankara", "lesion"), ("dentiro", "cavity")):
        for healthy in (False, True) if name in ready else ():
            films = [(i, s) for i, s in ready[name] if s["healthy"] == healthy]
            print(f"  {name}: marked {sum(bool(marks(name, i, s, kind)) for i, s in films)} of {len(films)}", "healthy" if healthy else "with " + kind)
    jobs = [("pearl", D.ROOT, "root filling"), ("lesions", D.RESTORATION, "filling", "crown", "implant")]
    jobs += [(name, label, kind) for name in ("lesions", "mmdental") for label, kind in ((D.CARIES, "cavity"), (D.LESION, "lesion"))]
    jobs += [("dutch", D.CARIES, "cavity"), *(("mopg7", label, kind) for label, kind in ((D.CROWN, "crown"), (D.ROOT, "root filling"), (D.CARIES, "cavity")))]
    jobs += [("cluj", label, kind) for label, kind in ((D.FILLING, "filling"), (D.CROWN, "crown"), (D.ROOT, "root filling"), (D.IMPLANT, "implant"), (D.CARIES, "cavity"), (D.LESION, "lesion"), (D.IMPACTED, "impacted"), (D.STUMP, "stump"))]
    jobs += [("mopg7", D.STUMP, "stump"), ("dentex", D.IMPACTED, "impacted")]
    for name, label, *which in jobs:
        if name in ready:  # only the films of mmdental on which that was marked
            count(name, [(i, s) for i, s in ready[name] if name != "mmdental" or true_boxes(s, {label})], {label}, *which)
    if "dentex" in ready:
        tooth_scores(Path(folder) / "dentex", ready["dentex"], marks)


def tooth_scores(folder, films, marks):
    """DENTEX outlines whole teeth and gives their numbers."""
    right = wrong = total = 0
    found = {"decayed": [0, 0, 0, 0], "with a lesion": [0, 0, 0, 0]}
    for i, s in films:
        seen = json.loads((folder / f"{i}.json").read_text())["teeth"]
        for number, outline in s["teeth"]:
            on = [t for t in seen if cv2.pointPolygonTest(outline, t["at"], False) >= 0]
            total += 1
            if on:
                middle = outline.mean(0)
                same = min(on, key=lambda t: np.hypot(*(np.array(t["at"]) - middle)))["id"] == D.universal(number)
                right, wrong = right + same, wrong + (not same)
        for (name, count), label, kind, reach in zip(found.items(), (D.CARIES, D.LESION), ("cavity", "lesion"), (4, 25)):
            teeth = [p for c, p in s["polygons"] if c == label]
            spot, edge = np.zeros(s["size"][::-1], np.uint8), 2 * max(1, round(reach / s["factor"]))
            for n, p in enumerate(teeth, 1):  # a lesion lies around the root tip, so mostly beside the tooth
                cv2.fillPoly(spot, [np.round(p).astype(np.int32)], n)
                cv2.polylines(spot, [np.round(p).astype(np.int32)], True, n, edge)
            hit = set()
            for _, _, _, pixels in marks("dentex", i, s, kind):
                on = np.bincount(spot.ravel()[pixels], minlength=len(teeth) + 1)[1:]
                good = len(teeth) > 0 and on.max() >= 0.3 * len(pixels)
                hit |= {int(on.argmax())} if good else set()
                count[2] += 1
                count[3] += good
            count[0], count[1] = count[0] + len(hit), count[1] + len(teeth)
    print(f"  dentex: {right} of {total} teeth got their number ({right / total:.0%}), {wrong} another one, {total - right - wrong} none")
    for name, (hit, teeth, drawn, good) in found.items():
        print(f"  dentex: marked {hit} of {teeth} teeth {name} ({hit / teeth:.0%}); {good} of {drawn} marks right ({good / max(drawn, 1):.0%})", flush=True)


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
        score, size = PANORAMIC.get(name, settings[name]) if films[0]["panoramic"] else settings[name]
        total = sum(len(hits) for _, hits in done[name])
        found = sum(any(p >= score and s >= size for p, s in hit) for _, hits in done[name] for hit in hits)
        shown = [share for marks, _ in done[name] for p, s, share in marks if p >= score and s >= size]
        wrong = sum(share < 0.3 for share in shown)
        print(f"  {name}: finds {found} of {total} ({found / max(total, 1):.0%}); {len(shown) - wrong} of {len(shown)} marks right; {wrong / len(films):.2f} wrong per film, {len(films)} films", flush=True)


# Lowest score and smallest size shown, chosen on --split val. web/xray/model.mjs uses the same ones.
SETTINGS = {"filling": (0.6, 200), "crown": (0.6, 200), "restoration": (0.6, 200), "root filling": (0.7, 200), "implant": (0.5, 200), "lesion": (0.8, 200), "cavity": (0.4, 50), "impacted": (0.4, 800), "stump": (0.5, 300)}
PANORAMIC = {"cavity": (0.5, 50), "lesion": (0.55, 200), "filling": (0.6, 100), "crown": (0.7, 600), "implant": (0.7, 200)}  # where panoramics need others


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("cv", "teeth", "kinds", "files", "page"))
    parser.add_argument("--data", required=True)
    parser.add_argument("--models", nargs="+", default=[], help="for cv: one per fold, in fold order")
    parser.add_argument("--split", choices=("val", "test"), default="test", help="for kinds")
    parser.add_argument("--keep", help="for kinds: save every mark here, to choose SETTINGS from")
    parser.add_argument("--page", help="for files and page: the folder with the lists of films and the page's marks")
    parser.add_argument("--encoder", default=ENCODER)
    parser.add_argument("--threshold", type=float, default=SETTINGS["cavity"][0], help="for page: the lowest score of a cavity that is shown")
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
    if args.what == "files":
        page_files(args.data, args.page)
    if args.what == "page":
        page_scores(args.data, args.page, args.threshold)


if __name__ == "__main__":
    main()
