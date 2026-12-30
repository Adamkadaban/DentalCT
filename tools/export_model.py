"""Export an inferred label map into private, browser-sized lab assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from segment_experiments import describe, write_mesh


def positioned_mesh(mask, path, spacing, origin_zyx, step):
    descriptor = write_mesh(mask, path, spacing, step)
    if descriptor:
        with path.open("r+b") as stream:
            count = int(np.frombuffer(stream.read(8), dtype="<u4")[0])
            positions = np.frombuffer(stream.read(count * 12), dtype="<f4").copy().reshape(-1, 3)
            positions += np.asarray(origin_zyx)[::-1] * spacing
            stream.seek(8)
            stream.write(positions.astype("<f4").tobytes())
    return descriptor


def run(volume_path, inference_dir, model_dir, crop_dir, full_dir):
    volume = np.load(volume_path, mmap_mode="r")
    labels = np.load(inference_dir / "labels.npy", mmap_mode="r")
    inference = json.loads((inference_dir / "inference.json").read_text())
    inference["nnunetv2"] = version("nnunetv2")
    inference["nibabel"] = version("nibabel")
    checkpoint_hash = hashlib.sha256()
    with (model_dir / "fold_0" / "checkpoint_final.pth").open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            checkpoint_hash.update(chunk)
    inference["checkpoint_sha256"] = checkpoint_hash.hexdigest()
    dataset = json.loads((model_dir / "dataset.json").read_text())
    names = {int(value): key for key, value in dataset["labels"].items() if isinstance(value, int)}
    for label, fdi in [(40, "46"), (41, "47"), (42, "48")]:
        if fdi not in names.get(label, ""):
            raise ValueError(f"Unexpected tooth label mapping: {label}: {names.get(label)}")
    if labels.shape != volume.shape:
        raise ValueError("Source and prediction shapes differ")
    spacing = inference["spacing_mm"]
    method = {
        "id": "learned", "name": "Learned tooth model", "family": "Learned segmentation",
        "status": "completed", "processing_spacing_mm": 0.5,
        "seconds": inference["seconds"], "parameters": inference,
        "note": "Public TotalSegmentator teeth checkpoint, executed directly with nnU-Net on the full scan. The default skull-cropping cascade was bypassed for the narrow field of view. FDI labels are model predictions, not verified tooth identities.",
        "warnings": [
            "No expert validation. Model resampling to 0.50 mm cannot preserve all native 0.15 mm detail.",
            "An initial native-grid probability export exceeded VM RAM. The displayed run uses a 0.50 mm input and returns hard labels by nearest neighbor.",
        ],
        "merged_seeds": [], "labels": "learned.raw",
    }

    manifest = json.loads((crop_dir / "manifest.json").read_text())
    origin = manifest["origin_zyx"]
    slices = tuple(slice(start, start + size) for start, size in zip(origin, manifest["shape"]))
    source = labels[slices]
    crop = np.zeros(source.shape, np.uint8)
    for model_id, candidate in [(40, 1), (41, 2), (42, 3)]:
        crop[source == model_id] = candidate
    crop.tofile(crop_dir / "learned.raw")
    config = {"candidates": manifest["candidates"], "spacing_mm": spacing}
    segments = describe(crop, config)
    for segment in segments:
        segment["mesh"] = write_mesh(crop == segment["id"], crop_dir / f"learned-{segment['id']}.mesh", spacing)
    crop_method = dict(method, segments=segments)
    crop_method["note"] += " Model classes FDI 46/47/48 are displayed as candidates A/B/C for comparison with the manual seeds."
    manifest["methods"] = [m for m in manifest["methods"] if m["id"] != "learned"] + [crop_method]
    (crop_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    full_dir.mkdir(parents=True, exist_ok=True)
    factor = 4
    display = volume[::factor, ::factor, ::factor]
    display.astype("<i2").tofile(full_dir / "volume.raw")
    preview_labels = np.zeros(display.shape, np.uint8)
    tooth_ids = [i for i in range(11, 43) if np.any(labels == i)]
    colors = ["#61c9d2", "#f0b66b", "#b2a1ed", "#9dcd86", "#e596ac"]
    candidates, segments = [], []
    bounds = ndi.find_objects(labels, max_label=77)
    for index, label in enumerate(tooth_ids):
        name = names[label]
        fdi = re.search(r"fdi(\d{2})$", name, flags=re.IGNORECASE)
        if fdi is None:
            raise ValueError(f"Tooth label has no expected FDI suffix: {name}")
        fdi_number = int(fdi.group(1))
        quadrant, position = divmod(fdi_number, 10)
        universal = {1: 9 - position, 2: 8 + position, 3: 25 - position, 4: 24 + position}[quadrant]
        candidate = index + 1
        candidates.append({
            "id": candidate, "name": f"Predicted #{universal} (FDI {fdi_number})",
            "anatomy": name.rsplit("_fdi", 1)[0].replace("_", " "),
            "fdi": fdi_number, "universal": universal,
            "color": colors[index % len(colors)], "seeds_zyx": [], "model_label": label,
        })
        preview_labels[labels[::factor, ::factor, ::factor] == label] = candidate
        bbox = bounds[label - 1]
        mask = labels[bbox] == label
        base = np.array([s.start for s in bbox])
        centroid = (np.array(ndi.center_of_mass(mask)) + base) / factor
        count = int(mask.sum())
        _, components = ndi.label(mask)
        touches = any(s.start == 0 or s.stop == length for s, length in zip(bbox, labels.shape))
        mesh = positioned_mesh(mask, full_dir / f"learned-{candidate}.mesh", spacing, base, 2)
        segments.append({
            "id": candidate, "voxels": count, "volume_mm3": round(count * spacing ** 3, 1),
            "components": components, "touches_boundary": touches,
            "centroid_zyx": centroid.tolist(), "mesh": mesh,
        })
    preview_labels.tofile(full_dir / "learned.raw")
    jaw = (labels[::2, ::2, ::2] == 1) | (labels[::2, ::2, ::2] == 2)
    context = write_mesh(jaw, full_dir / "context.mesh", spacing * 2, step=2)
    full = {
        "schema": 1, "shape": list(display.shape), "spacing_mm": spacing * factor,
        "origin_zyx": [0, 0, 0], "axes": manifest["axes"], "volume": "volume.raw",
        "candidates": candidates, "bone_seeds_zyx": [],
        "context": context, "context_note": "Gray context is the model-predicted jaw mask, not expert ground truth.",
        "seed_note": "US tooth numbers with FDI in parentheses are automatic predictions, not confirmed identities. Source previews use 0.60 mm; use the posterior comparison for native slices.",
        "methods": [dict(method, segments=segments)], "versions": manifest["versions"],
        "limitations": [
            "Automatic FDI predictions; no expert verification of numbering or boundaries.",
            "Source preview is sampled at 0.60 mm to bound browser memory, not for clinical assessment.",
            "Model inference uses 0.50 mm voxels; mesh display does not restore lost detail.",
            "Volumes use the prediction on the source grid; source-grid sampling is not native model resolution.",
            "Pulp, disease and canal counts are not assessed.",
        ],
    }
    (full_dir / "manifest.json").write_text(json.dumps(full, indent=2))
    print(f"Exported {len(candidates)} predicted tooth classes and posterior comparator.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("volume", "inference", "model", "crop", "full"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.volume, args.inference, args.model, args.crop, args.full)
