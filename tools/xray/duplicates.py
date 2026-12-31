"""List training films that also appear, under any name, among the films used for testing.

The public sets share films. Writes duplicates_<kind>.txt, and train.py leaves those films out.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", required=True)
parser.add_argument("--kind", choices=("small", "panoramic"), required=True)
args = parser.parse_args()
root, films = args.data, D.small_films if args.kind == "small" else D.panoramics
alike = 0.975 if args.kind == "small" else 0.985  # panoramics all look a bit the same


def small(s):
    a = cv2.resize(np.array(s["image"]()), (72, 72), interpolation=cv2.INTER_AREA)
    turns = [np.rot90(b, k) for b in (a, a[:, ::-1]) for k in range(4)]
    flat = np.stack(turns).astype(np.float32).reshape(8, -1)
    return (flat - flat.mean(1, keepdims=True)) / (flat.std(1, keepdims=True) + 1e-6)


train = [s for _, group in films(root, "train") for s in group]
test = [s for _, group in films(root, "test") for s in group]
print("training films", len(train), "test films", len(test), flush=True)
known = np.stack([small(s)[0] for s in test])
found = {}
for s in train:
    score = small(s) @ known.T / known.shape[1]
    turn, i = np.unravel_index(score.argmax(), score.shape)
    if score[turn, i] > alike:
        found[s["name"]] = (test[i]["name"], float(score[turn, i]))
for a, (b, score) in found.items():
    print(a, "=", b, round(score, 4))
(Path(root) / f"duplicates_{args.kind}.txt").write_text("\n".join(sorted(found)) + "\n")
print(len(found), "training films are also test films")
