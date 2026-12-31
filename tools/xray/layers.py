"""Save an earlier model's view of every small training film: layers/<film>.png.

Red is the teeth, green fillings and crowns, blue cavities, at half the model's scale. decay.py finds the
places where cavities form in it. On films without cavity labels, train.py takes the teeth where that
model saw nothing at all as healthy.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
from evaluate import load  # noqa: E402
from train import ENCODER, leave, predict, rest  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--folder", default="layers", help="where to save them, inside --data")
parser.add_argument("--duty", default="1")
parser.add_argument("--every", type=int, default=1, help="only every nth film, for a quick look")
args = parser.parse_args()
model = load([args.model], ENCODER)[0]
folder = Path(args.data) / args.folder
folder.mkdir(exist_ok=True)
count = 0
for _, films in sorted(D.small_films(args.data, "train"), key=lambda pair: pair[0] != "tichy"):
    for i, s in enumerate(films):
        out = folder / (s["name"].replace("/", "_") + ".png")
        if out.exists() or i % args.every:
            continue
        size, image = tuple(max(1, round(v * s["factor"] / 2)) for v in s["size"]), np.array(s["image"]())
        began = time.monotonic()
        maps = predict(model, image, s["factor"], flips=False)
        rest(began, args.duty)
        maps = D.settle(maps)
        layers = [cv2.resize(m, size, interpolation=cv2.INTER_AREA) for m in (maps[D.CARIES], maps[[D.FILLING, D.CROWN]].max(0), maps[D.TOOTH])]
        cv2.imwrite(str(out), (np.dstack(layers) * 255).astype(np.uint8))
        count += 1
        leave(args.duty)
print(count, "films")
