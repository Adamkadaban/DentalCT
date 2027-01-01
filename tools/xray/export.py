"""Convert a trained X-ray model for the browser: web/xray/small.onnx or panoramic.onnx.

Input: one square gray tile, scaled by MEAN and STD in train.py. Output: one map per
channel in data.py, probabilities times 255, averaged over the tile and its mirror image. Weights are stored as float16.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from export_onnx import half_weights  # noqa: E402
from train import ENCODER, build  # noqa: E402


class Reader(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        chance = self.net(torch.cat([x, x.flip(3)])).sigmoid()
        return (chance[0] + chance[1].flip(2)) * 127.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+", required=True, help="the weights are averaged if there are several: only for models that grew out of each other")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tile", type=int, default=640)
    parser.add_argument("--encoder", default=ENCODER)
    args = parser.parse_args()
    parts = [torch.load(p, map_location="cpu") for p in args.model]
    net = build(args.encoder, pretrained=False, classes=len(parts[0]["segmentation_head.0.bias"]))
    net.load_state_dict({k: sum(p[k].float() for p in parts).div(len(parts)).to(v.dtype) if v.is_floating_point() else v for k, v in parts[0].items()})
    reader, tile = Reader(net).eval(), torch.randn(1, 1, args.tile, args.tile)
    torch.onnx.export(reader, tile, str(args.out), input_names=["image"], output_names=["maps"], opset_version=17, dynamo=False)
    onnx.save(half_weights(onnx.load(str(args.out))), str(args.out))
    got = onnxruntime.InferenceSession(str(args.out)).run(None, {"image": tile.numpy()})[0]
    with torch.no_grad():
        print("largest difference from PyTorch (of 255):", float(np.abs(got - reader(tile).numpy()).max()))
    print("bytes:", args.out.stat().st_size, "sha256:", hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
