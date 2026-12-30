# /// script
# requires-python = ">=3.10"
# ///
"""Export a released nnU-Net checkpoint to a browser-runnable ONNX patch model.

The graph takes one z-scored tile (1, 1, z, y, x) and returns per-voxel uint8
argmax labels, so the browser never reads back 78-channel logits. Spatial axes
are dynamic: the browser uses the training patch size on the CPU and smaller
tiles on GPUs with little memory (z a multiple of 16, y/x of 32).
Weights are stored as float16 and cast to float32 inside the graph: half the
download, full-precision arithmetic. Run on dedicated compute.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def half_weights(model):
    """Store large float32 initializers as float16 followed by a Cast to float32."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph, casts, kept = model.graph, [], []
    for tensor in graph.initializer:
        array = numpy_helper.to_array(tensor)
        if array.dtype == np.float32 and array.size >= 1024:
            half = numpy_helper.from_array(array.astype(np.float16), tensor.name + "_f16")
            kept.append(half)
            casts.append(helper.make_node("Cast", [half.name], [tensor.name], to=TensorProto.FLOAT))
        else:
            kept.append(tensor)
    del graph.initializer[:]
    graph.initializer.extend(kept)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)
    onnx.checker.check_model(model)
    return model


def chunk_argmax(model, group=13):
    """Replace final Conv -> ArgMax with grouped convs and a running best.

    The 78-class teeth head otherwise materialises a full-resolution logits tensor (about 0.5 GB
    for one 64x160x160 tile) just to take its argmax. Groups of `group` channels with a strict
    greater-than update give the same labels (first maximum wins, as in torch.argmax).
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    nodes = list(graph.node)
    argmax = next(n for n in nodes if n.op_type == "ArgMax")
    conv = next(n for n in nodes if n.output[0] == argmax.input[0])
    if conv.op_type != "Conv":
        raise ValueError("ArgMax is not fed by the segmentation Conv")
    consumers = [n for n in nodes if argmax.input[0] in n.input]
    if len(consumers) != 1:
        raise ValueError("Logits are used by more than ArgMax")
    initializers = {t.name: t for t in graph.initializer}
    producers = {o: n for n in nodes for o in n.output}

    def source(name):
        """Return (array, was_cast_from_fp16) for a weight/bias input."""
        if name in initializers:
            return numpy_helper.to_array(initializers[name]), False
        cast = producers[name]
        return numpy_helper.to_array(initializers[cast.input[0]]), True

    weight, weight_half = source(conv.input[1])
    bias, bias_half = source(conv.input[2]) if len(conv.input) > 2 else (np.zeros(weight.shape[0], np.float32), False)
    classes = weight.shape[0]
    axis = next(a.i for a in argmax.attribute if a.name == "axis")
    keepdims = next((a.i for a in argmax.attribute if a.name == "keepdims"), 1)
    if axis != 1:
        raise ValueError("Expected argmax over channels")
    new_nodes, new_inits = [], []
    best, index = None, None
    for g, start in enumerate(range(0, classes, group)):
        stop = min(classes, start + group)
        names = {k: f"chunk{g}_{k}" for k in ("w", "b", "wf", "bf", "logits", "max", "arg", "argoff", "off", "gt", "best", "index")}
        for key, array, half in (("w", weight[start:stop], weight_half), ("b", bias[start:stop], bias_half)):
            if half:
                new_inits.append(numpy_helper.from_array(array.astype(np.float16), names[key] + "16"))
                new_nodes.append(helper.make_node("Cast", [names[key] + "16"], [names[key + "f"]], to=TensorProto.FLOAT))
            else:
                new_inits.append(numpy_helper.from_array(array.astype(np.float32), names[key + "f"]))
        new_nodes.append(helper.make_node("Conv", [conv.input[0], names["wf"], names["bf"]], [names["logits"]], **{a.name: helper.get_attribute_value(a) for a in conv.attribute}))
        new_nodes.append(helper.make_node("ReduceMax", [names["logits"]], [names["max"]], axes=[1], keepdims=1))
        new_nodes.append(helper.make_node("ArgMax", [names["logits"]], [names["arg"]], axis=1, keepdims=1))
        if g == 0:
            best, index = names["max"], names["arg"]
            continue
        new_inits.append(numpy_helper.from_array(np.array(start, np.int64), names["off"]))
        new_nodes.append(helper.make_node("Add", [names["arg"], names["off"]], [names["argoff"]]))
        new_nodes.append(helper.make_node("Greater", [names["max"], best], [names["gt"]]))
        new_nodes.append(helper.make_node("Where", [names["gt"], names["max"], best], [names["best"]]))
        new_nodes.append(helper.make_node("Where", [names["gt"], names["argoff"], index], [names["index"]]))
        best, index = names["best"], names["index"]
    if not keepdims:
        new_inits.append(numpy_helper.from_array(np.array([1], np.int64), "chunk_squeeze_axes"))
        new_nodes.append(helper.make_node("Squeeze", [index, "chunk_squeeze_axes"], [argmax.output[0]]))
    else:
        new_nodes.append(helper.make_node("Identity", [index], [argmax.output[0]]))
    position = nodes.index(conv)
    kept = [n for n in nodes if n is not conv and n is not argmax]
    del graph.node[:]
    graph.node.extend(kept[:position] + new_nodes + kept[position:])
    graph.initializer.extend(new_inits)
    # Drop the now-unused full head weights (and their casts).
    used = {i for n in graph.node for i in n.input}
    for name in (conv.input[1], conv.input[2] if len(conv.input) > 2 else None):
        if name and name not in used and name in producers:
            cast = producers[name]
            graph.node.remove(cast)
            name = cast.input[0]
        if name and name not in {i for n in graph.node for i in n.input}:
            for t in list(graph.initializer):
                if t.name == name:
                    graph.initializer.remove(t)
    onnx.checker.check_model(model)
    return model


def main():
    import onnx
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    predictor = nnUNetPredictor(device=torch.device("cpu"), use_mirroring=False, allow_tqdm=False)
    fold = args.fold if args.fold == "all" else int(args.fold)
    predictor.initialize_from_trained_model_folder(str(args.model), use_folds=(fold,), checkpoint_name=args.checkpoint)
    network = predictor.network
    network.load_state_dict(predictor.list_of_parameters[0])
    network.decoder.deep_supervision = False
    network.eval()
    configuration = predictor.configuration_manager
    patch = list(configuration.patch_size)

    class Labels(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return torch.argmax(self.net(x), dim=1).to(torch.uint8)

    wrapped = Labels(network).eval()
    example = torch.randn(1, 1, *patch)
    full = args.out.with_suffix(".fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(wrapped, example, str(full), input_names=["image"], output_names=["labels"],
                          opset_version=args.opset, dynamo=False, do_constant_folding=True,
                          dynamic_axes={"image": {2: "z", 3: "y", 4: "x"}, "labels": {1: "z", 2: "y", 3: "x"}})
    model = half_weights(onnx.load(str(full)))
    if len(json.loads((args.model / "dataset.json").read_text())["labels"]) > 16:
        model = chunk_argmax(model)
    onnx.save(model, str(args.out))
    full.unlink()
    labels = json.loads((args.model / "dataset.json").read_text())["labels"]
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    meta = {
        "file": args.out.name, "sha256": digest, "bytes": args.out.stat().st_size,
        "patch_size_zyx": patch, "spacing_mm": list(configuration.spacing),
        "normalization": configuration.normalization_schemes,
        "labels": {str(v): k for k, v in labels.items() if isinstance(v, int)},
        "source": {"folder": args.model.name, "fold": args.fold, "checkpoint": args.checkpoint},
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("file", "bytes", "patch_size_zyx", "spacing_mm", "normalization")}))


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 4 and sys.argv[1] == "--rechunk":
        import onnx
        onnx.save(chunk_argmax(onnx.load(sys.argv[2])), sys.argv[3])
    else:
        main()
