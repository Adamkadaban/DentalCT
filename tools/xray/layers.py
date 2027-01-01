"""Save an earlier model's view of every training film: layers/<film>.png.

Red is the teeth, green fillings and crowns, blue cavities, at half the model's scale. decay.py finds the
places where cavities form in it. On films without cavity labels, train.py takes the teeth where that
model saw nothing at all as healthy.

With --panoramics, green is root-tip lesions instead. train.py takes the outlines of impacted teeth and
leftover roots from it, because their labels are only boxes. Several models can be averaged there, and the
one for small films sees more when it reads the teeth 1.5 times as large: panoramic.pt small.pt@1.5@640
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import evaluate  # noqa: E402
from evaluate import load, page_maps  # noqa: E402
from train import ENCODER, leave, predict, rest  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", required=True)
parser.add_argument("--model", nargs="+", required=True, help="checkpoint, or checkpoint@size@tile for panoramics")
parser.add_argument("--folder", default="layers", help="where to save them, inside --data")
parser.add_argument("--duty", default="1")
parser.add_argument("--every", type=int, default=1, help="only every nth film, for a quick look")
parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"), help="only the Ith of N parts, to run several side by side")
parser.add_argument("--panoramics", action="store_true")
parser.add_argument("--encoder", default=ENCODER)
args = parser.parse_args()
parts = [(one + "@1@512").split("@")[:3] for one in args.model]  # the page reads panoramics in tiles of 512
models = load([path for path, _, _ in parts], args.encoder)


def panoramic(image, factor, settle=D.settle):
    """The average of what the models see. Where the teeth are, the first one decides."""
    D.settle, seen = lambda maps: maps, []
    for model, (_, size, tile) in zip(models, parts):
        evaluate.SIZE = int(tile)
        seen.append(page_maps(model, image, factor * float(size), True, evaluate.SIZE * 3 // 4))
    D.settle, maps = settle, sum(seen) / len(seen)
    maps[D.TOOTH] = seen[0][D.TOOTH]
    return settle(maps)


folder = Path(args.data) / args.folder
folder.mkdir(exist_ok=True)
count = 0
groups = D.panoramics(args.data, "train") if args.panoramics else D.small_films(args.data, "train")
for name, films in sorted(groups, key=lambda pair: pair[0] != "tichy"):
    for i, s in enumerate(films):
        out = folder / (s["name"].replace("/", "_") + ".png")
        if out.exists() or i % args.every or i % args.part[1] != args.part[0]:
            continue
        size, image = tuple(max(1, round(v * s["factor"] / 2)) for v in s["size"]), np.array(s["image"]())
        began = time.monotonic()
        maps = panoramic(image, s["factor"]) if args.panoramics else D.settle(predict(models[0], image, s["factor"], flips=False))
        rest(began, args.duty)
        layers = [cv2.resize(m, size, interpolation=cv2.INTER_AREA) for m in (maps[D.CARIES], maps[D.LESION] if args.panoramics else maps[[D.FILLING, D.CROWN]].max(0), maps[D.TOOTH])]
        cv2.imwrite(str(out), (np.dstack(layers) * 255).astype(np.uint8))
        count += 1
        leave(args.duty)
print(count, "films")
