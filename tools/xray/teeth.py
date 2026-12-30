"""Outline teeth on the training bitewings with a first-round model.

train.py then clips the dentists' boxes to these outlines, so cavities on touching teeth stay apart.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
from evaluate import ensemble, load  # noqa: E402
from train import ENCODER  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", required=True)
parser.add_argument("--models", nargs="+", required=True)
args = parser.parse_args()
models = load(args.models, ENCODER)
maps = [ensemble(models, s["image"]())[1] for s in D.tichy(args.data)]
np.save(Path(args.data) / "tichy_teeth.npy", np.stack(maps).astype(np.float16))
