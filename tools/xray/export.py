"""Convert a trained X-ray model for the browser: web/xray/small.onnx or panoramic.onnx.

Input: one square gray tile, scaled by MEAN and STD in train.py. Outputs, averaged over the tile and its mirror
image: "maps", one per channel in data.py, probabilities times 255; "size", how large the teeth are (size.py); and
for panoramics "numbers", the chance of every tooth number at a quarter of the resolution (number.py). Weights are
stored as float16.

python tools/xray/export.py --model small.pt --size small_size.pt --out web/xray/small.onnx
python tools/xray/export.py --model panoramic.pt --size panoramic_size.pt --numbers numbers.pt --tile 512 --out web/xray/panoramic.onnx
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
from number import MIRROR, Numbers, whole  # noqa: E402
from size import Size, pooled  # noqa: E402
from train import ENCODER, build  # noqa: E402


class Reader(torch.nn.Module):
    def __init__(self, net, size, numbers=None):
        super().__init__()
        self.net, self.size, self.numbers = net, size, numbers
        self.register_buffer("mirror", torch.tensor(MIRROR))

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        features = self.net.encoder(torch.cat([x, x.flip(3)]))
        chance = self.net.segmentation_head(self.net.decoder(features)).sigmoid()
        out = [(chance[0] + chance[1].flip(2)) * 127.5, self.size(pooled(features)).mean(0)]
        if self.numbers is not None:
            chance = self.numbers(features[-4:]).softmax(1)
            out.append((chance[0] + chance[1].flip(2)[self.mirror]) / 2)
        return tuple(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+", required=True, help="the weights are averaged if there are several: only for models that grew out of each other")
    parser.add_argument("--size", required=True, help="from size.py")
    parser.add_argument("--numbers", help="from number.py, for the panoramic model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tile", type=int, default=640)
    parser.add_argument("--encoder", default=ENCODER)
    args = parser.parse_args()
    parts = [torch.load(p, map_location="cpu") for p in args.model]
    net = build(args.encoder, pretrained=False, classes=len(parts[0]["segmentation_head.0.bias"]))
    net.load_state_dict({k: sum(p[k].float() for p in parts).div(len(parts)).to(v.dtype) if v.is_floating_point() else v for k, v in parts[0].items()})
    size, numbers = Size(), Numbers() if args.numbers else None
    size.load_state_dict(torch.load(args.size, map_location="cpu"))
    if numbers:
        numbers.load_state_dict(whole(torch.load(args.numbers, map_location="cpu")))
    reader, tile = Reader(net.float(), size, numbers).eval(), torch.randn(1, 1, args.tile, args.tile)
    names = ["maps", "size", "numbers"][: 3 if numbers else 2]
    torch.onnx.export(reader, tile, str(args.out), input_names=["image"], output_names=names, opset_version=17, dynamo=False)
    onnx.save(half_weights(onnx.load(str(args.out))), str(args.out))
    got = onnxruntime.InferenceSession(str(args.out)).run(None, {"image": tile.numpy()})
    with torch.no_grad():
        for name, a, b in zip(names, got, reader(tile)):
            print(f"{name}: largest difference from PyTorch {float(np.abs(a - b.numpy()).max()):.4f}, largest value {float(np.abs(a).max()):.1f}")
    print("bytes:", args.out.stat().st_size, "sha256:", hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
