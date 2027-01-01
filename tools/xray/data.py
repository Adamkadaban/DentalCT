"""Datasets for the X-ray model.

Expected layout under --data (licences and links in web/models/NOTICE.md):
  tichy/     bitewings, cavities boxed by eight dentists
  dutch/     bitewings from seven practices, polygons: cavities, most of them beside fillings
  lesions/   periapicals, polygons: cavities, root-tip lesions, restorations
  pearl/     periapicals, polygons: root canal fillings
  cluj/      panoramics, boxes: cavities, fillings, crowns, root canals, implants, root-tip lesions
  pai_*.parquet     panoramics, boxes: root-tip lesions
  direct/    extracted teeth, each from five angles, outlines agreed by three dentists: early cavities
  ankara/    periapicals sorted into healthy and with a root-tip lesion, nothing outlined
  dentiro/   periapicals of single teeth, sorted into healthy, decayed, crowned and mid-treatment
  panoradent/       panoramics, boxes: cavities, root-tip lesions, root-canal-treated teeth
  mopg7/     panoramics from three clinics, tight boxes: cavities, crowns, root canal fillings
  hybrid/    panoramics from four countries, loose boxes: fillings, crowns, bridges, root canals, implants
  mdopg/     children's panoramics, polygons: cavities, also very small ones
  baskent/   panoramics, 640 px wide, tight boxes: fillings (gray ones too), crowns, root canal fillings,
             implants, impacted wisdom teeth
  sts/       panoramics, 640 px wide, outlines of all teeth
  asuncion/  panoramics, polygons: every tooth with its number, for number.py
  brar/, dentemr/, molar48/  panoramics from China and Iraq on which nothing was marked
  denpar_*.parquet  periapicals, tooth masks
  mmdental/  periapicals from three practices, boxes: cavities and root-tip lesions, some of them. For testing.
  acta/      bitewings. The final cavity test only: never train or tune on it.
  dentex/    panoramics, polygons around numbered teeth: decayed, with a root-tip lesion, impacted. For testing.

Every sample is a dict: image() -> gray uint8, factor (scale to the model's tooth size), panoramic,
thorough (False where many findings were left out), and what is labelled in it. Channels a set doesn't label are left out of the loss, not taken as empty.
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

CHANNELS = ("caries", "tooth", "filling", "crown", "root_filling", "implant", "lesion", "impacted", "stump")
CARIES, TOOTH, FILLING, CROWN, ROOT, IMPLANT, LESION, IMPACTED, STUMP = range(9)
RESTORATION = 9  # filling, crown or implant, when a set doesn't say which
WHOLE = (IMPACTED, STUMP)  # teeth that never came through, and roots left behind: only on panoramics
FDI = [q * 10 + n for q in (1, 2, 3, 4) for n in range(1, 9)]  # tooth numbers; number.py counts them from 1 in this order
EXPERTS = range(1, 6)  # annotators E0-E4; 6 to 8 are the less experienced ones
CLUJ = {4: CARIES, 2: FILLING, 1: CROWN, 3: ROOT, 0: IMPLANT, 7: LESION, 6: IMPACTED, 8: STUMP}  # see its legend.txt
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
    return normalise(cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH))


def size_of(source):
    from PIL import Image

    return Image.open(io.BytesIO(source) if isinstance(source, bytes) else source).size


def content(image):
    """The part of a picture inside its empty margins, if they are wide: (x0, y0, x1, y1). Must match content() in web/xray/image.mjs."""
    height, width = image.shape

    def empty(lines):  # how many lines from the edge on look like the first one
        busy = (np.abs(lines - lines[0].mean()) > 6).sum(1) > lines.shape[1] * 0.04
        return int(busy.argmax()) if busy.any() else len(lines)

    a = np.asarray(image).astype(np.float32)
    x0, y0, x1, y1 = empty(a.T), empty(a), width - empty(a.T[::-1]), height - empty(a[::-1])
    w, h = x1 - x0, y1 - y0
    return (x0, y0, x1, y1) if w > width * 0.3 and h > height * 0.3 and (w < width * 0.9 or h < height * 0.9) else (0, 0, width, height)


def sample(name, image, width, height, labelled, panoramic=False, **rest):
    factor = PANORAMIC_WIDTH / width if panoramic else WIDTH / max(width, height)
    return {"name": name, "image": image, "size": (width, height), "factor": factor, "panoramic": panoramic, "labelled": labelled, "polygons": [], "boxes": [], "maps": {}, "certain": {}, "unsure": [], "guess": {}, "doubt": {}, "seen": None, "thorough": True, **rest}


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


def unlabelled(file, size):
    """Where an earlier model saw a cavity well away from dental work, from layers.py."""
    layers = cv2.imread(file)
    away = cv2.distanceTransform((layers[..., 1] < 128).astype(np.uint8), cv2.DIST_L2, 3) > 17  # a millimetre
    return cv2.resize(layers[..., 0] * away.astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)


def dutch(root, split):
    """Split by patient: "train", "val" (about a third), or "all". The study was about cavities beside
    fillings, and there the labels are thorough. Away from fillings many cavities were never outlined."""
    base = Path(root) / "dutch"
    data = json.loads((base / "annotations.json").read_text())
    kind = {c["id"]: c["name"].split()[0].lower() for c in data["categories"]}  # primary, or secondary: beside a filling
    marks = collections.defaultdict(list)
    for a in data["annotations"]:
        marks[a["image_id"]] += [(kind[a["category_id"]], np.array(p, np.float32).reshape(-1, 2)) for p in a["segmentation"]]
    for item in data["images"]:
        name = item["file_name"]
        part = "val" if int(hashlib.sha256(name.split("-")[1].encode()).hexdigest(), 16) % 10 < 3 else "train"
        if split not in (part, "all"):
            continue
        shapes, size = marks[item["id"]], (item["width"], item["height"])
        layers = Path(root) / "layers" / ("dutch_" + name + ".png")
        doubt = Later({CARIES: partial(unlabelled, str(layers), size)}) if layers.exists() else {}
        yield sample("dutch/" + name, partial(read, str(base / "images" / name), Path(root) / "cache" / ("dutch_" + Path(name).stem + ".npy")), *size, {CARIES}, polygons=[(CARIES, p) for _, p in shapes], doubt=doubt, kinds=[k for k, _ in shapes], centres=[p.mean(0) for _, p in shapes])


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
        yield sample("lesions/" + Path(f).name, partial(read, f, Path(root) / "cache" / ("lesions_" + Path(f).name + ".npy")), w, h, {CARIES, LESION, RESTORATION}, polygons=shapes, doubt=hint(root, "lesions/" + Path(f).name, CARIES), centres=[p.mean(0) for _, p in shapes])


def hint(root, name, channel):
    """An earlier model's map of a film, from hints.py: {channel: uint8 map} or nothing."""
    f = Path(root) / "hints" / (name.replace("/", "_") + ".npy")
    return Later({channel: partial(np.load, f)}) if f.exists() else {}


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
            # About two teeth, 27 mm, which is 950 pixels. The page can't know that and reads them at WIDTH.
            film["factor"] = 1150 / w
            if guess:
                ys, xs = np.nonzero(guess[LESION] > 150)
                film["centres"] = [(float(xs.mean()), float(ys.mean()))] if len(xs) else None
            yield film


def dentiro(root, split):
    """Healthy teeth, which have nothing to find, and decayed ones, where only the tooth as a whole is
    labelled. Two clinics: "train" is the first, "val" and "test" are patients of the second."""
    base = Path(root) / "dentiro"
    for row in csv.DictReader((base / "metadata.csv").open(encoding="utf-8-sig")):
        kind, part = row["class_label"], "train"
        if row["hospital_id"] != "HOSP1":
            part = "val" if int(hashlib.sha256(row["patient_id"].encode()).hexdigest(), 16) % 2 else "test"
        if kind not in ("Healthy", "Caries") or part != split:
            continue
        f, name = base / kind / row["filename"], "dentiro/" + row["filename"]
        healthy = kind == "Healthy"
        film = sample(name, partial(read, str(f)), 512, 512, set(range(len(CHANNELS))) - {TOOTH, *WHOLE} | {RESTORATION} if healthy else set(), healthy=healthy)
        film["factor"] = 1.5  # one tooth, about 22 mm, fills the picture
        if not healthy:
            layers = Path(root) / "layers" / (name.replace("/", "_") + ".png")
            film["guess"] = Later({CARIES: partial(suspected, str(layers), (512, 512))}) if layers.exists() else {}
        yield film


def seen(root, name):
    """An earlier model's view of a panoramic, from layers.py --panoramics, if there is one."""
    f = Path(root) / "layers_pano" / (name.replace("/", "_") + ".png")
    return str(f) if f.exists() else None


def suspected(file, size):
    """Where an earlier model saw a cavity, from layers.py."""
    return cv2.resize(cv2.imread(file)[..., 0], size, interpolation=cv2.INTER_LINEAR)


def direct(root):
    """227 extracted teeth on black, so the tooth's own outline is exact too. 12-bit pictures of 25 um pixels."""
    base = Path(root) / "direct"

    def outlines(f, channel):
        if channel == CARIES:
            return (cv2.imread(str(base / "consensus" / f), cv2.IMREAD_UNCHANGED) > 0).astype(np.float32)
        image = cv2.GaussianBlur(np.array(picture(f)), (0, 0), 2)
        tooth = (image > 0.5 * cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]).astype(np.uint8)
        lines, _ = cv2.findContours(tooth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return cv2.drawContours(tooth, lines, -1, 1, -1).astype(np.float32)  # with the pulp

    def picture(f):
        return read(str(base / "image" / f), Path(root) / "cache" / ("direct_" + f[:-4] + ".npy"))

    for f in sorted(os.listdir(base / "image")):
        mask = cv2.imread(str(base / "consensus" / f), cv2.IMREAD_UNCHANGED)
        spots = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))[3][1:]
        film = sample("direct/" + f[:-4], partial(picture, f), mask.shape[1], mask.shape[0], {CARIES, TOOTH}, maps=Later({c: partial(outlines, f, c) for c in (CARIES, TOOTH)}), centres=[tuple(s) for s in spots])
        film["factor"] = 0.875  # 40 pixels per millimetre against the model's 35
        yield film


def pearl(root, split):
    for label in sorted(glob.glob(str(Path(root) / "pearl/**" / split / "labels/*.txt"), recursive=True)):
        f = glob.glob(glob.escape(str(Path(label).parent.parent / "images" / Path(label).stem)) + ".*")[0]
        w, h = size_of(f)
        shapes = [(ROOT, p * [w, h]) for c, p in polygon_rows(label) if c == 1]
        yield sample("pearl/" + Path(f).name, partial(read, f, Path(root) / "cache" / ("pearl_" + Path(f).name + ".npy")), w, h, {ROOT}, polygons=shapes, centres=[p.mean(0) for _, p in shapes])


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
        yield sample("cluj/" + f.name, partial(read, str(f), Path(root) / "cache" / ("cluj_" + split.replace("/", "_") + "_" + f.stem + ".npy")), w, h, set(CLUJ.values()), panoramic=True, thorough=False, seen=seen(root, "cluj/" + f.name), boxes=boxes, centres=[(x + bw / 2, y + bh / 2) for _, (x, y, bw, bh) in boxes])


def rows(path, columns):
    """Parquet rows a few at a time: these files hold gigabytes of pictures."""
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
        yield from batch.to_pylist()


def unpacked(root, name, content):
    """Writes a picture out of a parquet file once and gives its path, so that memory holds paths only."""
    f = Path(root) / "cache" / "raw" / name
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        partly = f.with_suffix(f".{os.getpid()}")
        partly.write_bytes(content)
        partly.rename(f)
    return str(f)


def pai(root, split="train"):
    for f in sorted(glob.glob(str(Path(root) / ("pai_" + split + "*.parquet")))):
        for row in rows(f, ["image_id", "image", "width", "height", "objects"]):
            boxes = [(LESION, tuple(map(float, b))) for b in row["objects"]["bbox"]]
            name = "pai_" + row["image_id"]
            yield sample("pai/" + row["image_id"], partial(read, unpacked(root, name, row["image"]["bytes"]), Path(root) / "cache" / (name + ".npy")), int(row["width"]), int(row["height"]), {LESION}, panoramic=True, thorough=False, seen=seen(root, "pai/" + row["image_id"]), boxes=boxes, centres=[(x + w / 2, y + h / 2) for _, (x, y, w, h) in boxes])


def panoradent(root, split):
    base = Path(root) / "panoradent"
    kinds = {2: CARIES, 6: LESION, 7: LESION, 4: IMPACTED, 9: STUMP}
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
        yield sample("panoradent/" + f.name, partial(read, str(f), Path(root) / "cache" / ("pd_" + f.stem + ".npy")), w, h, {CARIES, LESION, ROOT, *WHOLE}, panoramic=True, thorough=False, seen=seen(root, "panoradent/" + f.name), boxes=boxes, unsure=[(ROOT, b) for b in treated], centres=[(x + bw / 2, y + bh / 2) for _, (x, y, bw, bh) in boxes])


def mopg7(root, split="train"):
    base = Path(root) / "mopg7"
    kinds = {1: CROWN, 2: ROOT, 3: CARIES, 4: STUMP}
    data = json.loads((base / f"annotations/instances_{split}.json").read_text())
    marks = collections.defaultdict(list)
    for a in data["annotations"]:
        marks[a["image_id"]].append((a["category_id"], tuple(map(float, a["bbox"]))))
    for item in data["images"]:
        w, h = item["width"], item["height"]
        if w < 1000:  # thumbnails
            continue
        name = Path(item["file_name"]).name
        boxes = [(kinds[c], b) for c, b in marks[item["id"]] if c in kinds]
        # Broken-down teeth, usually by decay. And wisdom teeth, of which only some are impacted.
        broken = [(CARIES if c == 4 else IMPACTED, b) for c, b in marks[item["id"]] if c in (4, 5)]
        yield sample("mopg7/" + name, partial(read, str(base / "images" / split / name), Path(root) / "cache" / ("mopg7_" + Path(name).stem + ".npy")), w, h, {*kinds.values(), IMPACTED}, panoramic=True, thorough=False, seen=seen(root, "mopg7/" + name), boxes=boxes, unsure=broken, centres=[(x + bw / 2, y + bh / 2) for _, (x, y, bw, bh) in boxes])


def hybrid(root):
    """A relabelled mix of older public sets, whose own terms the mix can't change. So the Tufts Dental
    Database (US) and DENTEX (Switzerland, share-alike) are left out. Cavity boxes cover whole teeth: not used."""
    import xml.etree.ElementTree as ET

    base = Path(root) / "hybrid"
    kinds = {"Dental_fillings": FILLING, "crown": CROWN, "bridge": CROWN, "Root_canal_treated": ROOT, "implant": IMPLANT}
    for item in ET.parse(base / "Dental_Label/annotations.xml").getroot().iter("image"):
        name, w, h = item.get("name"), int(item.get("width")), int(item.get("height"))
        f = base / "Shiv_labeled-Dataset" / name
        if Path(name).stem.endswith(("_US", "_Switzerland")) or not f.exists():
            continue
        boxes, posts = [], []
        for b in item.iter("box"):
            x0, y0, x1, y1 = (float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
            if b.get("label") in kinds:
                boxes.append((kinds[b.get("label")], (x0, y0, x1 - x0, y1 - y0)))
            elif b.get("label") == "dental post":  # metal in a root, which is none of the kinds
                posts += [(c, (x0, y0, x1 - x0, y1 - y0)) for c in (FILLING, CROWN, ROOT, IMPLANT)]
        yield sample("hybrid/" + name, partial(read, str(f), Path(root) / "cache" / ("hybrid_" + Path(name).stem + ".npy")), w, h, set(kinds.values()), panoramic=True, thorough=False, seen=seen(root, "hybrid/" + name), boxes=boxes, unsure=posts, centres=[(x + bw / 2, y + bh / 2) for _, (x, y, bw, bh) in boxes])


def baskent(root, split="train"):
    """Shared at 640 x 640, so the pictures are stretched back to the usual shape of a panoramic first.
    Every fourth patient is held out."""
    base, kinds, size = Path(root) / "baskent", {0: CROWN, 1: FILLING, 2: IMPACTED, 3: IMPLANT, 4: ROOT}, (PANORAMIC_WIDTH // 2, PANORAMIC_WIDTH // 4)

    def wide(source):
        cache = Path(root) / "cache" / ("baskent_" + Path(source).name.split("_")[0] + ".npy")
        if not cache.exists():
            cache.parent.mkdir(exist_ok=True)
            partly = cache.with_suffix(f".{os.getpid()}.npy")
            np.save(partly, cv2.resize(read(source), size, interpolation=cv2.INTER_CUBIC))
            partly.rename(cache)
        return np.load(cache, mmap_mode="r")

    for f in sorted(base.glob("*/images/*.jpg")):
        if (int(f.name.split("-")[0]) % 4 == 0) != (split == "val"):
            continue
        boxes = []
        for line in (f.parent.parent / "labels" / (f.stem + ".txt")).read_text().splitlines():
            c, cx, cy, bw, bh = (float(v) for v in line.split()[:5])
            if c in kinds:
                boxes.append((kinds[c], ((cx - bw / 2) * size[0], (cy - bh / 2) * size[1], bw * size[0], bh * size[1])))
        yield sample("baskent/" + f.name.split("_")[0], partial(wide, str(f)), *size, set(kinds.values()), panoramic=True, seen=seen(root, "baskent/" + f.name.split("_")[0]), boxes=boxes, centres=[(x + bw / 2, y + bh / 2) for _, (x, y, bw, bh) in boxes])


def sts(root, split="train"):
    """Every fifth film is held out. Shared at 640 x 320."""
    size = (PANORAMIC_WIDTH // 2, PANORAMIC_WIDTH // 4)

    def larger(source, teeth):
        if teeth:
            return (cv2.resize(cv2.imread(source, cv2.IMREAD_GRAYSCALE), size, interpolation=cv2.INTER_LINEAR) > 127).astype(np.float32)
        return cv2.resize(read(source), size, interpolation=cv2.INTER_CUBIC)

    for i, f in enumerate(sorted((Path(root) / "sts").glob("[AC]-PXI/Labeled/Image/*.png"))):
        mask = str(f).replace("/Image/", "/Mask/")
        if (i % 5 == 4) != (split == "val") or cv2.imread(mask, cv2.IMREAD_GRAYSCALE).mean() < 5:
            continue  # a few weren't outlined
        yield sample("sts/" + f.stem, partial(larger, str(f), False), *size, {TOOTH}, panoramic=True, maps=Later({TOOTH: partial(larger, mask, True)}))


def universal(fdi):
    """The number of a tooth as American dentists count, from 1 to 32."""
    quarter, n = divmod(fdi, 10)
    return {1: 9 - n, 2: 8 + n, 3: 25 - n, 4: 24 + n}[quarter]


def asuncion(root, split="train"):
    """(picture, number of every pixel), as arrays in the cache. Every sixth film is held out. The set counts
    the teeth like American dentists do, from 1 to 32."""
    base, cache = Path(root) / "asuncion/d2", Path(root) / "cache"
    for i, f in enumerate(sorted((base / "ann").glob("*.json"), key=lambda f: int(f.name.split(".")[0]))):
        if (i % 6 == 5) != (split == "val"):
            continue
        name = "asuncion_" + f.name.split(".")[0]
        picture, numbers = cache / f"{name}.npy", cache / f"{name}_teeth.npy"
        if not (picture.exists() and numbers.exists()):
            cache.mkdir(exist_ok=True)
            read(str(base / "img" / f.name[:-5]), picture)
            marks = json.loads(f.read_text())
            out = np.zeros((marks["size"]["height"], marks["size"]["width"]), np.uint8)
            shapes = [(int(o["classTitle"]), np.array(o["points"]["exterior"], np.int32)) for o in marks["objects"] if len(o["points"]["exterior"]) > 2]
            number = {universal(f): i for i, f in enumerate(FDI, 1)}
            for n, p in sorted(shapes, key=lambda s: -cv2.contourArea(s[1])):
                cv2.fillPoly(out, [p], number[n])
            np.save(numbers, out)
        yield str(picture), str(numbers)


def unmarked(root):
    """Panoramics without any marks. An earlier model's view of them (layers.py) stands in."""
    for name, pattern in (("brar", "brar/level_*/*.jpg"), ("dentemr", "dentemr/*/panoramic_radiographs/*.png"), ("molar48", "molar48/Molar48-OPG/1-Raw data/A-whole mouth/*")):
        for f in sorted(Path(root).glob(pattern)):
            w, h = size_of(f)
            yield sample(f"{name}/{f.stem}", partial(read, str(f), Path(root) / "cache" / f"{name}_{f.stem}.npy"), w, h, set(), panoramic=True, seen=seen(root, f"{name}/{f.stem}"), centres=None)


def mdopg(root, split="train"):
    """Every fifth film is held out. "z" marks the part of the film that was read."""
    base = Path(root) / "mdopg/MD_OPG"
    for i, f in enumerate(sorted((base / "OPG_Annotation").glob("*.json"))):
        if (i % 5 == 4) != (split == "val"):
            continue
        data = json.loads(f.read_text())
        name = f.name.replace("_Ann_.json", "_opg_.png")
        shapes = [np.array(s["points"], np.float32) for s in data["shapes"] if s["label"] in ("p", "o") and len(s["points"]) > 2]
        yield sample("mdopg/" + name, partial(read, str(base / "OPG_Image" / name), Path(root) / "cache" / ("mdopg_" + Path(name).stem + ".npy")), data["imageWidth"], data["imageHeight"], {CARIES}, panoramic=True, polygons=[(CARIES, p) for p in shapes], centres=[p.mean(0) for p in shapes])


def dentex(root):
    """The validation and test films. teeth: [(FDI number, polygon)] of everything labelled, healthy teeth too."""
    base, kinds = Path(root) / "dentex", {"1": CARIES, "2": CARIES, "3": CARIES, "7": LESION, "6": IMPACTED}  # in Turkish: decay, curettage, root canal, lesion, buried
    films = []
    data = json.loads((base / "validation_triple.json").read_text())
    marks = collections.defaultdict(list)
    for a in data["annotations"]:
        marks[a["image_id"]].append(((IMPACTED, CARIES, LESION, CARIES)[a["category_id_3"]], (a["category_id_1"] + 1) * 10 + a["category_id_2"] + 1, np.array(a["segmentation"][0], np.float32).reshape(-1, 2)))
    films += [(base / "validation_data/quadrant_enumeration_disease/xrays" / i["file_name"], (i["width"], i["height"]), marks[i["id"]]) for i in data["images"]]
    for f in sorted((base / "test/disease/label").glob("*.json")):
        data = json.loads(f.read_text())
        labels = [(s["label"].split("-"), np.array(s["points"], np.float32)) for s in data["shapes"]]
        films.append((base / "test/disease/input" / (f.stem + ".png"), (data["imageWidth"], data["imageHeight"]), [(kinds.get(k[0]), int(k[-1]), p) for k, p in labels if k[-1].isdigit() and len(p) > 2]))
    for f, size, teeth in films:
        yield sample("dentex/" + f.stem, partial(read, str(f)), *size, {CARIES, LESION, IMPACTED}, panoramic=True, polygons=[(k, p) for k, _, p in teeth if k is not None], teeth=[(n, p) for _, n, p in teeth])


def tooth_map(source):
    """A thin gap is left between touching teeth so the viewer can tell them apart."""
    teeth = cv2.imread(source, cv2.IMREAD_UNCHANGED)
    teeth = (teeth[..., 0] if teeth.ndim == 3 else teeth).astype(np.float32)
    kernel = np.ones((5, 5))
    highest = cv2.dilate(teeth, kernel)
    lowest = -cv2.dilate(-np.where(teeth > 0, teeth, 999), kernel)
    return ((teeth > 0) & (highest == lowest)).astype(np.uint8)


class Later(dict):
    """Maps that are made when they are used: {channel: function}."""

    def items(self):
        return [(k, v() if callable(v) else v) for k, v in super().items()]

    def __getitem__(self, key):
        v = super().__getitem__(key)
        return v() if callable(v) else v


def denpar(root, split):
    for row in rows(Path(root) / ("denpar_" + split + ".parquet"), ["id", "image", "tooth_mask"]):
        name = f"denpar_{split}_{row['id']}"
        picture, mask = unpacked(root, name, row["image"]["bytes"]), unpacked(root, name + "_teeth", row["tooth_mask"]["bytes"])
        w, h = size_of(picture)
        yield sample("denpar/" + str(row["id"]), partial(read, picture, Path(root) / "cache" / (name + ".npy")), w, h, {TOOTH}, maps=Later({TOOTH: partial(tooth_map, mask)}))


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


def mmdental(root):
    """Films on which at least one cavity or lesion was marked. Others there may have gone unmarked, so
    this shows how much is found and which model is better, not how many marks are wrong."""
    import xml.etree.ElementTree as ET

    base = Path(root) / "mmdental"
    pictures = {f.name: f for f in base.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png")}
    kinds = {"Caries": CARIES, "Periapical Lesion (PL)": LESION}
    films = []
    for f in sorted(base.rglob("annotations.xml")):
        for item in ET.parse(f).getroot().iter("image"):
            boxes = [(b.get("label"), *(float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))) for b in item.iter("box")]
            films.append((pictures[Path(item.get("name")).name], [(kinds[k], (x0, y0, x1 - x0, y1 - y0)) for k, x0, y0, x1, y1 in boxes if k in kinds]))
    for names in sorted(f for f in base.rglob("obj.names") if "Pa X-Ray" in str(f)):
        label = names.read_text().split("\n")
        for f in sorted((names.parent / "obj_train_data").rglob("*.txt")):
            picture = next((pictures[f.stem + e] for e in (".jpg", ".JPG", ".jpeg", ".png") if f.stem + e in pictures), None)
            if picture:
                w, h = size_of(picture)
                rows = [line.split() for line in f.read_text().splitlines()]
                films.append((picture, [(kinds[label[int(r[0])]], ((float(r[1]) - float(r[3]) / 2) * w, (float(r[2]) - float(r[4]) / 2) * h, float(r[3]) * w, float(r[4]) * h)) for r in rows if label[int(r[0])] in kinds]))
    for i, (picture, boxes) in enumerate(films):
        if boxes:  # numbered, because the file names may be people's names
            yield sample(f"mmdental/{i}", partial(read, str(picture)), *size_of(picture), {CARIES, LESION}, boxes=boxes, centres=None)


def small_films(root, side):
    """Every bitewing and periapical used for training ("train") or for choosing and testing ("test")."""
    other = ("test",) if side == "test" else ("train",)
    both = ("val", "test") if side == "test" else ("train",)
    yield "lesions", lesions(root, other[0])
    yield "dutch", dutch(root, "val" if side == "test" else "train")
    for split in both:
        yield "pearl", pearl(root, split)
        yield "ankara", ankara(root, split)
        yield "dentiro", dentiro(root, split)
    for split in ("validation", "test") if side == "test" else ("train",):
        yield "denpar", denpar(root, split)
    if side == "test":
        yield "acta", acta(root)
    else:
        yield "tichy", tichy(root)


def panoramics(root, side):
    """The same for panoramics."""
    if side == "train":
        yield from (("cluj", cluj(root)), ("panoradent", panoradent(root, "train")), ("pai", pai(root)), ("mopg7", mopg7(root)), ("hybrid", hybrid(root)), ("mdopg", mdopg(root)), ("baskent", baskent(root)), ("sts", sts(root)), ("unmarked", unmarked(root)))
        return
    for split in ("valid", "test", "test_alte_cabinete/Ext-validation"):
        yield "cluj", cluj(root, split)
    yield "panoradent", panoradent(root, "test")
    for split in ("val", "test"):
        yield "mopg7", mopg7(root, split)


def shared(root):
    """Names of training films that are also test films, from duplicates.py."""
    return {line for f in Path(root).glob("duplicates_*.txt") for line in f.read_text().split("\n")} - {""}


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
