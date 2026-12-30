"""Average the weights of a model and its fine-tuned successor: often keeps the strengths of both."""

import argparse

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("before")
parser.add_argument("after")
parser.add_argument("out")
parser.add_argument("--share", type=float, default=0.75, help="weight of the successor")
args = parser.parse_args()
a, b = (torch.load(p, map_location="cpu") for p in (args.before, args.after))
torch.save({k: v * (1 - args.share) + b[k] * args.share if v.is_floating_point() else b[k] for k, v in a.items()}, args.out)
