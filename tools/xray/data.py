"""Datasets for the X-ray model.

Expected layout under --data (licences and links in web/models/NOTICE.md):
  tichy/     bitewings, cavities boxed by eight dentists
  lesions/   periapicals, polygons: cavities, root-tip lesions, restorations
  pearl/     periapicals, polygons: root canal fillings
  cluj/      panoramics, boxes: cavities, fillings, crowns, root canals, implants, root-tip lesions
  pai_*.parquet     panoramics, boxes: root-tip lesions
  ankara/    periapicals sorted into healthy and with a root-tip lesion, nothing outlined
  panoradent/       panoramics, boxes: cavities, root-tip lesions, root-canal-treated teeth
  denpar_*.parquet  periapicals, tooth masks
  acta/      bitewings. The final cavity test only: never train or tune on it.

Every sample is a dict: image() -> gray uint8, factor (scale to the model's tooth size), panoramic,
and what is labelled in it. Channels a set doesn't label are left out of the loss, not taken as empty.
"""

import collections
import csv
import glob
import hashlib
import io
import json
import os
from functools import partial
from pathlib import Path

import cv2
import numpy as np

CHANNELS = ("caries", "tooth", "filling", "crown", "root_filling", "implant", "lesion")
CARIES, TOOTH, FILLING, CROWN, ROOT, IMPLANT, LESION = range(7)
RESTORATION = 7  # filling, crown or implant, when a set doesn't say which
EXPERTS = range(1, 6)  # annotators E0-E4; 6 to 8 are the less experienced ones
CLUJ = {4: CARIES, 2: FILLING, 1: CROWN, 3: ROOT, 0: IMPLANT, 7: LESION}  # see its legend.txt
# lesions/classes.txt. The dataset's web page swaps the first two; the counts it gives fit this order.
LESIONS = {0: CARIES, 1: LESION, 2: RESTORATION}
# Pixels across a 40 mm film, and across a panoramic. Panoramics are read with smaller teeth, which is
# all the detail they have and lets the model see further around each spot.
WIDTH, PANORAMIC_WIDTH = 1400, 3480
# The bitewings only have cavities labelled. These lists, by position in the set, were made by eye
# from contact sheets so that the model also sees bitewings without dental work.
NO_WORK = {0, 2, 3, 5, 7, 11, 14, 18, 19, 20, 21, 24, 27, 30, 32, 33, 34, 43, 44, 45, 46, 47, 52, 53, 55, 60, 61, 65, 72, 77, 78, 79, 97, 99}
MAYBE = {ROOT: {4, 15, 16, 17, 26, 28, 31, 42, 51, 69, 73, 74, 84, 98}, CROWN: {4, 15, 16, 28, 31, 42, 74, 75, 76, 96, 98}, IMPLANT: {42}, LESION: {4, 28}}
METAL_FILLINGS = {1, 6, 8, 9, 25, 40, 48, 50, 58, 62, 64, 86, 90, 91, 93}  # and no crowns: the white blobs are fillings
WORK = (FILLING, CROWN, ROOT, IMPLANT, RESTORATION)


def normalise(image):
    """Percentile stretch over the exposed area. Must match normalise() in web/xray/image.mjs."""
    image = image.astype(np.float32)
    inside = image[image > image.max() * 0.02]
    low, high = np.percentile(inside if inside.size > 1000 else image, (0.5, 99.5))
    return (np.clip((image - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8)


def on_teeth(caries, tooth):
    """Cavities only exist on teeth; this also cuts the map along the gap between touching teeth.
    Must match onTeeth() in web/xray/image.mjs."""
    return caries * np.clip((tooth - 0.5) / 0.3, 0, 1)


def settle(maps):
    """Raw model maps to what the page shows: cavities on teeth only, and one kind per restoration.
    Must match settle() in web/xray/image.mjs."""
    maps = maps.copy()
    maps[CARIES] = on_teeth(maps[CARIES], maps[TOOTH])
    kinds = maps[[FILLING, CROWN, IMPLANT]]
    maps[[FILLING, CROWN, IMPLANT]] = kinds * (kinds == kinds.max(0))
    return maps


def read(source, cache=None):
    """Decodes once: panoramics are large, and decoding them for every crop would starve the GPU."""
    if cache is not None:
        cache = Path(cache)
        if not cache.exists():
            cache.parent.mkdir(exist_ok=True)
            partly = cache.with_suffix(f".{os.getpid()}.npy")
            np.save(partly, read(source))
            partly.rename(cache)
        return np.load(cache, mmap_mode="r")
    raw = np.frombuffer(source, np.uint8) if isinstance(source, bytes) else np.fromfile(source, np.uint8)
    return normalise(cv2.imdecode(raw, 0))


def size_of(source):
    from PIL import Image

    return Image.open(io.BytesIO(source) if isinstance(source, bytes) else source).size


def sample(name, image, width, height, labelled, panoramic=False, **rest):
    factor = PANORAMIC_WIDTH / width if panoramic else WIDTH / max(width, height)
    return {"name": name, "image": image, "size": (width, height), "factor": factor, "panoramic": panoramic, "labelled": labelled, "polygons": [], "boxes": [], "maps": {}, "certain": {}, "unsure": [], "guess": {}, "doubt": {}, **rest}


def metal(image):
    """White blobs on a bitewing that aren't the edge of the sensor."""
    white = (cv2.GaussianBlur(image, (0, 0), 2) > 238).astype(np.uint8)
    count, label, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((7, 7))))
    keep = [i for i in range(1, count) if stats[i, 4] > 0.0008 * image.size and stats[i, 3] < 0.6 * image.shape[0]]
    return np.isin(label, keep).astype(np.float32)


def tichy(root):
    """Soft consensus: each pixel holds the weighted share of dentists who marked it."""
    base = Path(root) / "tichy/dental_rtg_test"
    data = json.loads((base / "test_annotations_anonymized.json").read_text())
    outlines = Path(root) / "tichy_teeth.npy"  # from teeth.py
    teeth = np.load(outlines).astype(np.float32) if outlines.exists() else None
    marks = collections.defaultdict(list)
    for a in data["annotations"]:
        marks[a["image_id"]].append((a["category_id"], a["bbox"]))
    for index, item in enumerate(data["images"]):
        image = read(base / "images" / item["file_name"])
        target, total = np.zeros(image.shape, np.float32), 0
        for annotator in range(1, 9):
            weight = 1.0 if annotator in EXPERTS else 0.5
            one = np.zeros(image.shape, np.float32)
            for who, (x, y, w, h) in marks[item["id"]]:
                if who == annotator:
                    cv2.ellipse(one, ((x + w / 2, y + h / 2), (max(w, 2), max(h, 2)), 0), 1.0, -1)
            target += weight * one
            total += weight
        target /= total
        if teeth is not None:
            target = on_teeth(target, teeth[index])
        centres = [(b[0] + b[2] / 2, b[1] + b[3] / 2) for _, b in marks[item["id"]]]
        labelled = {CARIES} | {c for c in MAYBE if index not in MAYBE[c]} | (set(WORK) if index in NO_WORK else set())
        certain = {c: metal(image) for c in (FILLING, RESTORATION)} if index in METAL_FILLINGS else {}
        yield sample(item["file_name"], lambda image=image: image, image.shape[1], image.shape[0], labelled, maps={CARIES: target}, certain=certain, marks=marks[item["id"]], centres=centres)


def polygon_rows(path):
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        values = [float(v) for v in line.split()]
        if values:
            yield int(values[0]), np.array(values[1:], np.float32).reshape(-1, 2)


def lesion_split(root):
    """Holds out about 15%, keeping look-alike films (retakes, same patient) on one side."""
    files = sorted(glob.glob(str(Path(root) / "lesions/images/*")))
    small = []
    for f in files:
        a = cv2.resize(cv2.imread(f, 0), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        small.append((a - a.mean()) / (a.std() + 1e-6))
    alike = np.stack(small) @ np.stack(small).T / 1024 > 0.93
    group = list(range(len(files)))

    def find(i):
        while group[i] != i:
            i = group[i]
        return i

    for i, j in zip(*np.nonzero(np.triu(alike, 1))):
        group[find(j)] = find(i)
    members = collections.defaultdict(list)
    for i in range(len(files)):
        members[find(i)].append(files[i])
    test, order = set(), sorted(members.values())
    np.random.default_rng(0).shuffle(order)
    for g in order:
        if len(test) + len(g) <= 0.15 * len(files):
            test.update(g)
    return [f for f in files if f not in test], sorted(test)


def lesions(root, split):
    train, test = lesion_split(root)
    label_of = {Path(p).stem: p for p in glob.glob(str(Path(root) / "lesions/**/*.txt"), recursive=True)}
    files = train if split == "train" else test
    size = {f: size_of(f) for f in files}
    own = {f: [(LESIONS[c], p * size[f]) for c, p in polygon_rows(label_of[Path(f).stem])] for f in files}
    # Many films are in the set twice, and 28% of the cavities drawn on one copy are missing on the
    # other. Copies share their labels.
    small = [cv2.resize(cv2.imread(f, 0), (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for f in files]
    small = np.stack([(a - a.mean()) / (a.std() + 1e-6) for a in small])
    same = small @ small.T / small.shape[1] > 0.985
    for i, f in enumerate(files):
        w, h = size[f]
        shapes = list(own[f])
        for j in np.flatnonzero(same[i]):
            if j == i or size[files[j]] != (w, h):
                continue
            for c, p in own[files[j]]:
                x, y = p.mean(0)
                if not any(k == c and cv2.pointPolygonTest(q.astype(np.float32), (float(x), float(y)), False) >= 0 for k, q in shapes):
                    shapes.append((c, p))
        yield sample("lesions/" + Path(f).name, partial(read, f), w, h, {CARIES, LESION, RESTORATION}, polygons=shapes, doubt=hint(root, "lesions/" + Path(f).name, CARIES), centres=[p.mean(0) for _, p in shapes])


def hint(root, name, channel):
    """An earlier model's map of a film, from hints.py: {channel: uint8 map} or nothing."""
    f = Path(root) / "hints" / (name.replace("/", "_") + ".npy")
    return {channel: np.load(f)} if f.exists() else {}


def ankara(root, split):
    """Split by patient. Healthy films are proof of no lesion. On the others only the film is labelled,
    so an earlier model's strongest area stands in for the lesion, and unclear areas are left out."""
    for kind in ("healthy_root", "lesion"):
        for f in sorted(glob.glob(str(Path(root) / "ankara" / kind / "*"))):
            part = int(hashlib.sha256(Path(f).name.split("_")[0].encode()).hexdigest(), 16) % 10
            if split != ("test" if part < 2 else "val" if part == 2 else "train"):
                continue
            w, h = size_of(f)
            name = "ankara/" + Path(f).name
            guess = {} if kind == "healthy_root" else hint(root, name, LESION)
            film = sample(name, partial(read, f), w, h, {LESION} if kind == "healthy_root" else set(), guess=guess, healthy=kind == "healthy_root")
            film["factor"] = 950 / w  # these show about two teeth, 27 mm
            if guess:
                ys, xs = np.nonzero(guess[LESION] > 150)
                film["centres"] = [(xs.mean(), ys.mean())] if len(xs) else None
            yield film


def pearl(root, split):
    for label in sorted(glob.glob(str(Path(root) / "pearl/**" / split / "labels/*.txt"), recursive=True)):
        f = glob.glob(glob.escape(str(Path(label).parent.parent / "images" / Path(label).stem)) + ".*")[0]
        w, h = size_of(f)
        shapes = [(ROOT, p * [w, h]) for c, p in polygon_rows(label) if c == 1]
        yield sample("pearl/" + Path(f).name, partial(read, f), w, h, {ROOT}, polygons=shapes, centres=[p.mean(0) for _, p in shapes])


def cluj(root, split="train"):
    base = Path(root) / "cluj" / split
    for f in sorted((base / "images").iterdir()):
        label = base / "labels" / (f.stem + ".txt")
        if not label.exists():
            continue
        w, h = size_of(f)
        boxes = []
        for line in label.read_text().splitlines():
            row = [float(v) for v in line.split()]
            if row and int(row[0]) in CLUJ:
                cx, cy, bw, bh = row[1:5]
                boxes.append((CLUJ[int(row[0])], ((cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h)))
        yield sample("cluj/" + f.name, partial(read, str(f), Path(root) / "cache" / ("cluj_" + split.replace("/", "_") + "_" + f.stem + ".npy")), w, h, set(CLUJ.values()), panoramic=True, boxes=boxes, centres=[(x + bw / 2, y + bh / 2) for _, (x, y, bw, bh) in boxes])


def pai(root, split="train"):
    import pandas as pd

    for f in sorted(glob.glob(str(Path(root) / ("pai_" + split + "*.parquet")))):
        for row in pd.read_parquet(f).itertuples():
            boxes = [(LESION, tuple(map(float, b))) for b in row.objects["bbox"]]
            yield sample("pai/" + row.image_id, partial(read, row.image["bytes"], Path(root) / "cache" / ("pai_" + row.image_id + ".npy")), int(row.width), int(row.height), {LESION}, panoramic=True, boxes=boxes, centres=[(x + w / 2, y + h / 2) for _, (x, y, w, h) in boxes])


def panoradent(root, split):
    base = Path(root) / "panoradent"
    kinds = {2: CARIES, 6: LESION, 7: LESION}
    for row in csv.DictReader((base / "splits/split_train_valid_test.csv").open()):
        if (row["split"] == "test") != (split == "test"):
            continue
        f = base / "images" / row["Image_ID"]
        w, h = size_of(f)
        boxes, treated = [], []
        for line in (base / "labels" / (f.stem + ".txt")).read_text().splitlines():
            c, cx, cy, bw, bh = (float(v) for v in line.split()[:5])
            box = ((cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h)
            if c in kinds:
                boxes.append((kinds[c], box))
            elif c == 3:
                treated.append(box)  # the whole tooth, crown and all, so only "somewhere in here"
        yield sample("panoradent/" + f.name, partial(read, str(f), Path(root) / "cache" / ("pd_" + f.stem + ".npy")), w, h, {CARIES, LESION, ROOT}, panoramic=True, boxes=boxes, unsure=[(ROOT, b) for b in treated], centres=[(x + bw / 2, y + bh / 2) for _, (x, y, bw, bh) in boxes])


def denpar(root, split):
    import pandas as pd

    kernel = np.ones((5, 5))
    for _, row in pd.read_parquet(Path(root) / ("denpar_" + split + ".parquet")).iterrows():
        teeth = cv2.imdecode(np.frombuffer(row["tooth_mask"]["bytes"], np.uint8), cv2.IMREAD_UNCHANGED)
        teeth = (teeth[..., 0] if teeth.ndim == 3 else teeth).astype(np.float32)
        # Leave a thin gap between touching teeth so the viewer can tell them apart.
        highest = cv2.dilate(teeth, kernel)
        lowest = -cv2.dilate(-np.where(teeth > 0, teeth, 999), kernel)
        tooth = ((teeth > 0) & (highest == lowest)).astype(np.float32)
        yield sample("denpar/" + str(row["id"]), partial(read, row["image"]["bytes"]), teeth.shape[1], teeth.shape[0], {TOOTH}, maps={TOOTH: tooth})


def acta(root):
    import tifffile

    base = Path(root) / "acta"

    def rows(name):
        for row in csv.DictReader(io.StringIO((base / name).read_text(errors="ignore"))):
            yield int(row["Bitewing"]), "".join(c for c in row["Surface"] if c.isalnum() and c.isascii()), row

    stage = {(n, s): int(row["Diagnose"]) for n, s, row in rows("ACTA-BW25-RefStandard.csv")}
    regions = collections.defaultdict(list)
    for n, s, row in rows("Proximal_Side_Regions.csv"):
        regions[n].append((s, [int(row[k]) for k in ("x1", "y1", "x2", "y2")], stage[n, s]))
    for n in range(1, 26):
        name = str(n).zfill(2) + ".tif"
        image = normalise(tifffile.imread(base / "1_Bitewings" / name))
        mask = tifffile.imread(base / "2_Proximal_Caries_Lesion_Delineations" / name)
        yield sample(name, lambda image=image: image, image.shape[1], image.shape[0], {CARIES}, mask=mask > 0, surfaces=regions[n])


def consensus(boxes, least=4):
    """Splits marks into lesions at least `least` dentists agree on, and disputed ones."""
    boxes = [(who, np.array(b, float)) for who, b in boxes]

    def overlap(a, b):
        w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
        h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
        return max(w, 0) * max(h, 0) / min(a[2] * a[3], b[2] * b[3])

    near = [[j for j in range(len(boxes)) if overlap(boxes[i][1], boxes[j][1]) > 0.4] for i in range(len(boxes))]
    used, sure, disputed = set(), [], []
    for i in sorted(range(len(boxes)), key=lambda i: -len(near[i])):
        if i in used:
            continue
        group = [j for j in near[i] if j not in used]
        used.update(group)
        box = np.median([boxes[j][1] for j in group], axis=0)
        (sure if len({boxes[j][0] for j in group}) >= least else disputed).append(box)
    return sure, disputed
