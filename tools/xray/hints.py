"""Save an earlier model's maps for films with incomplete labels: hints/<film>.npy.

Cavities on the lesions set, where some were never drawn, and lesions on the Ankara set, where only the
film as a whole is labelled. data.py says how they are used.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
from evaluate import load  # noqa: E402
from train import ENCODER, predict  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", required=True)
parser.add_argument("--models", nargs="+", required=True)
args = parser.parse_args()
models = load(args.models, ENCODER)
folder = Path(args.data) / "hints"
folder.mkdir(exist_ok=True)
for s in D.lesions(args.data, "train"):
    image = np.array(s["image"]())
    chance = np.max([predict(m, image, w / max(s["size"]))[D.CARIES] for m, w in zip(models, (1000, 1400))], 0)
    np.save(folder / (s["name"].replace("/", "_") + ".npy"), (chance * 255).astype(np.uint8))
strong = 0
for s in D.ankara(args.data, "train"):
    if s["healthy"]:
        continue
    image = np.array(s["image"]())
    chance = np.mean([predict(models[-1], image, w / s["size"][0])[D.LESION] for w in (700, 1000)], 0)
    strong += chance.max() > 0.6
    np.save(folder / (s["name"].replace("/", "_") + ".npy"), (chance * 255).astype(np.uint8))
print("lesion films with a clear area:", strong)
