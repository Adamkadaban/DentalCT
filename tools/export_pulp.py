"""Attach an independent binary pulp prediction to the private anatomy lab.

Tooth association is a display aid based on proximity to the existing model,
not independent numbering. Unassociated predictions remain label 239.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy
import skimage
from scipy import ndimage as ndi

from build_details import PULP_COLOR
from export_model import positioned_mesh
from pack_lab import pack


def associate_pulp(pulp, original_labels, candidates, details, spacing=0.15, max_distance_mm=1.5):
    associated = np.where(pulp > 0, 239, 0).astype(np.uint8)
    best = np.full(pulp.shape, np.inf, np.float32)
    for candidate in candidates:
        detail = details[candidate["universal"]]
        slices = tuple(slice(a, a + n) for a, n in zip(detail["origin_zyx"], detail["shape"]))
        prior = original_labels[slices]
        envelope = (prior == candidate["model_label"]) | (prior == candidate["model_label"] + 35)
        if not envelope.any():
            raise ValueError(f"No association envelope for tooth {candidate['universal']}")
        distance = ndi.distance_transform_edt(~envelope, sampling=spacing)
        best_region, result = best[slices], associated[slices]
        eligible = (pulp[slices] > 0) & (distance <= max_distance_mm) & (distance < best_region)
        result[eligible] = candidate["id"]
        best_region[eligible] = distance[eligible]
    return associated


def run(root, original_path, pulp_path, metadata_path):
    original = np.load(original_path, mmap_mode="r")
    pulp = np.load(pulp_path, mmap_mode="r")
    metadata = json.loads(metadata_path.read_text())
    if original.shape != pulp.shape or list(pulp.shape) != metadata["source_shape"]:
        raise ValueError("Independent pulp and original model geometry differ")
    overview = json.loads((root / "overview" / "manifest.json").read_text())
    details = {}
    for candidate in overview["candidates"]:
        details[candidate["universal"]] = json.loads((root / candidate["detail_manifest"]).read_text())
    associated = associate_pulp(pulp, original, overview["candidates"], details)
    np.save(root / "tapseg-associated.npy", associated)
    unassigned = int(np.count_nonzero(associated == 239))
    global_ids = {c["universal"]: c["id"] for c in overview["candidates"]}
    versions = {"numpy": np.__version__, "scipy": scipy.__version__, "skimage": skimage.__version__}
    paths = [root / "overview" / "manifest.json", root / "posterior" / "manifest.json"]
    paths += [root / candidate["detail_manifest"] for candidate in overview["candidates"]]
    for path in paths:
        manifest = json.loads(path.read_text())
        directory = path.parent
        is_overview = path.parent.name == "overview"
        origin = [0, 0, 0] if is_overview else manifest["origin_zyx"]
        shape = original.shape if is_overview else manifest["shape"]
        slices = tuple(slice(a, a + n) for a, n in zip(origin, shape))
        source = associated[slices]
        stride = 4 if is_overview else 1
        display = source[::stride, ::stride, ::stride]
        output = np.zeros(display.shape, np.uint8)
        segments = []
        bounds = ndi.find_objects(source, max_label=239)
        for candidate in manifest["candidates"]:
            global_id = global_ids[candidate["universal"]]
            output[display == global_id] = candidate["id"]
            bbox = bounds[global_id - 1] if global_id <= len(bounds) else None
            mesh, count = None, 0
            if bbox is not None:
                mask = source[bbox] == global_id
                count = int(mask.sum())
                mesh = positioned_mesh(
                    mask, directory / f"tapseg-{candidate['id']}.mesh",
                    0.15, [s.start for s in bbox], step=1,
                )
            segments.append({
                "id": candidate["id"], "tooth_id": candidate["id"],
                "kind": "pulp", "name": f"TAPSeg pulp space / predicted #{candidate['universal']}",
                "color": PULP_COLOR, "mesh": mesh, "voxels": count,
            })
        output[display == 239] = 239
        bbox = bounds[238] if len(bounds) >= 239 else None
        orphan_mesh, orphan_count = None, 0
        if bbox is not None:
            mask = source[bbox] == 239
            orphan_count = int(mask.sum())
            orphan_mesh = positioned_mesh(mask, directory / "tapseg-unassigned.mesh", 0.15, [s.start for s in bbox], step=1)
        segments.append({
            "id": 239, "tooth_id": None, "kind": "pulp", "name": "Unassociated pulp prediction",
            "color": "#e9c16e", "mesh": orphan_mesh, "voxels": orphan_count,
        })
        output.tofile(directory / "tapseg.raw")
        alternative = {
            "id": "tapseg", "name": "TAPSeg pulp", "labels": "tapseg.raw",
            "segments": segments, "processing_spacing_mm": metadata["processing_spacing_mm"],
            "source": "Independent released TAPSeg v0.1.0 binary pulp checkpoint",
            "parameters": metadata, "coverage": "Full scan inference",
            "association": {
                "rule": "Closest existing tooth/pulp envelope within 1.5 mm; identifiers are not independently predicted.",
                "unassigned_voxels_in_roi": orphan_count, "unassigned_voxels_full_scan": unassigned,
            },
            "warning": "Independent prediction, not expert validation or a canal count. Orange fragments are not associated with a tooth.",
        }
        manifest["anatomy"]["alternatives"] = [alternative]
        manifest["anatomy"]["export_versions"] = versions
        if manifest.get("kind") == "tooth-detail":
            manifest["versions"] = versions
        path.write_text(json.dumps(manifest, indent=2))
        pack(directory)
    print(f"Independent pulp export complete; {unassigned} unassociated native-grid voxels retained.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "original", "pulp", "metadata"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.original, args.pulp, args.metadata)
