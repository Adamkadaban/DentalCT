# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2,<3", "scipy>=1.14,<2", "scikit-image>=0.25,<0.27"]
# ///
"""Bounded, seeded tooth segmentation experiments; run on dedicated compute.

uv run tools/segment_experiments.py --input crop.npy --config seeds.json --out output
The config contains spacing_mm, origin_zyx, candidates (id, name, seeds_zyx),
and bone_seeds_zyx. Coordinates are relative to the crop, not patient identity.
No outputs are clinical ground truth. Raw arrays use ZYX order, little endian.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
import warnings
from pathlib import Path

import numpy as np
import scipy
import skimage
from scipy import ndimage as ndi
from skimage import measure, segmentation


def seed_markers(shape, config, factor=1):
    markers = np.zeros(shape, np.uint8)
    for candidate in config["candidates"]:
        for point in candidate["seeds_zyx"]:
            center = np.rint(np.array(point) / factor).astype(int)
            center = np.minimum(center, np.array(shape) - 1)
            radius = max(1, round(3 / factor))
            sl = tuple(slice(max(0, p - radius), min(n, p + radius + 1))
                       for p, n in zip(center, shape))
            markers[sl] = candidate["id"]
    return markers


def connected_from_seeds(mask, seeds):
    labels, _ = ndi.label(mask)
    ids = np.unique(labels[seeds])
    return np.isin(labels, ids[ids != 0])


def threshold_islands(image, markers, threshold):
    labels, _ = ndi.label(image >= threshold)
    output = np.zeros(image.shape, np.uint8)
    groups = []
    seen = set()
    for candidate in range(1, 4):
        hits = labels[markers == candidate]
        hits = hits[hits > 0]
        if not hits.size:
            continue
        component = int(np.bincount(hits).argmax())
        if component in seen:
            continue
        seen.add(component)
        mask = labels == component
        members = np.unique(markers[mask])
        members = [int(i) for i in members if i]
        output[mask] = candidate
        if len(members) > 1:
            groups.append(members)
    return output, groups


def competitive_markers(image, config, factor):
    markers = np.zeros(image.shape, np.uint8)
    markers[image < 450] = 4
    for axis in range(3):
        for edge in (0, -1):
            sl = [slice(None)] * 3
            sl[axis] = edge
            markers[tuple(sl)] = 4
    for point in config["bone_seeds_zyx"]:
        center = np.rint(np.array(point) / factor).astype(int)
        radius = max(1, round(4 / factor))
        sl = tuple(slice(max(0, p - radius), min(n, p + radius + 1))
                   for p, n in zip(center, image.shape))
        markers[sl] = 4
    foreground = seed_markers(image.shape, config, factor)
    markers[foreground > 0] = foreground[foreground > 0]
    return markers


def keep_seeded(labels, markers):
    output = np.zeros(labels.shape, np.uint8)
    for candidate in range(1, 4):
        output[connected_from_seeds(labels == candidate, markers == candidate)] = candidate
    return output


def expand_labels(labels, factor, shape):
    result = labels
    for axis in range(3):
        result = np.repeat(result, factor, axis=axis)
    return result[tuple(slice(0, n) for n in shape)].copy()


def write_mesh(mask, path, spacing, step=2):
    if not mask.any():
        return None
    padded = np.pad(mask.astype(np.uint8), 1)
    vertices, faces, _, _ = measure.marching_cubes(
        padded, level=0.5, spacing=(spacing,) * 3,
        step_size=step, allow_degenerate=False,
    )
    vertices -= spacing
    # ZYX -> XYZ has negative determinant; reverse winding as well.
    vertices = vertices[:, ::-1].copy().astype("<f4")
    faces = faces[:, ::-1].copy().astype("<u4")
    with path.open("wb") as stream:
        stream.write(np.array([len(vertices), len(faces)], dtype="<u4").tobytes())
        stream.write(vertices.tobytes())
        stream.write(faces.tobytes())
    return {"file": path.name, "vertices": len(vertices), "triangles": len(faces)}


def describe(labels, config):
    rows = []
    for candidate in config["candidates"]:
        mask = labels == candidate["id"]
        count = int(mask.sum())
        _, components = ndi.label(mask)
        touches = any(np.take(mask, edge, axis=axis).any()
                      for axis in range(3) for edge in (0, -1))
        centroid = ndi.center_of_mass(mask) if count else None
        rows.append({
            "id": candidate["id"], "voxels": count,
            "volume_mm3": round(count * config["spacing_mm"] ** 3, 1),
            "components": components, "touches_boundary": bool(touches),
            "centroid_zyx": list(centroid) if centroid else None,
        })
    return rows


def run(input_path, config_path, output):
    image = np.load(input_path).astype(np.int16)
    config = json.loads(config_path.read_text())
    if image.ndim != 3 or image.size > 15_000_000:
        raise ValueError("Provide a bounded 3D crop of at most 15 million voxels")
    if [c["id"] for c in config["candidates"]] != [1, 2, 3]:
        raise ValueError("This comparison expects exactly three candidate IDs: 1, 2, 3")
    for point in [p for c in config["candidates"] for p in c["seeds_zyx"]] + config["bone_seeds_zyx"]:
        if len(point) != 3 or any(p < 0 or p >= n for p, n in zip(point, image.shape)):
            raise ValueError(f"Seed outside crop: {point}")
    output.mkdir(parents=True, exist_ok=True)
    image.astype("<i2").tofile(output / "volume.raw")
    (output / "seeds.json").write_text(json.dumps(config, indent=2))
    markers = seed_markers(image.shape, config)
    smooth = ndi.gaussian_filter(image.astype(np.float32), 0.8)
    spacing = config["spacing_mm"]
    context = write_mesh(image > 650, output / "context.mesh", spacing, step=3)
    manifest = {
        "schema": 1, "shape": list(image.shape), "spacing_mm": spacing,
        "origin_zyx": config["origin_zyx"],
        "axes": "ZYX; X increases patient-left, Y posterior, Z superior",
        "volume": "volume.raw", "context": context, "candidates": config["candidates"],
        "bone_seeds_zyx": config["bone_seeds_zyx"],
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "skimage": skimage.__version__},
        "limitations": [
            "Three manually seeded posterior candidates, not automatic whole-mouth extraction.",
            "No expert masks or ground truth; volumes and method agreement are not accuracy.",
            "CBCT gray values are not calibrated HU. Parameters are scan-specific.",
            "Solid intensity isosurfaces are context, not independently segmented bone.",
            "Tooth surfaces use marching-cubes step 2; context step 3. Inspect native slices.",
            "Canal number and disease cannot be inferred from these experimental masks.",
        ],
        "methods": [],
    }

    def save(key, name, family, labels, start, parameters, note, factor=1, merges=None, notices=None):
        labels = labels.astype(np.uint8)
        labels.tofile(output / f"{key}.raw")
        rows = describe(labels, config)
        for row in rows:
            row["mesh"] = write_mesh(labels == row["id"], output / f"{key}-{row['id']}.mesh", spacing)
        record = {
            "id": key, "name": name, "family": family, "status": "completed",
            "labels": f"{key}.raw", "parameters": parameters,
            "processing_spacing_mm": spacing * factor,
            "seconds": round(time.perf_counter() - start, 2),
            "peak_process_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "note": note, "merged_seeds": merges or [], "warnings": notices or [],
            "segments": rows,
        }
        manifest["methods"].append(record)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"{key}: {record['seconds']}s; volumes {[r['volume_mm3'] for r in rows]}", flush=True)

    for threshold in (650, 1100):
        start = time.perf_counter()
        labels, merges = threshold_islands(smooth, markers, threshold)
        save(f"threshold-{threshold}", f"Threshold {threshold}", "Threshold islands", labels, start,
             {"lower_gray_value": threshold, "sigma_voxels": 0.8, "connectivity": 6},
             "Seed-matched connected islands. Shared components retain one ID: merged teeth are not silently split.",
             merges=merges)

    start = time.perf_counter()
    labels = np.zeros(image.shape, np.uint8)
    intervals = []
    overlaps = 0
    for candidate in range(1, 4):
        seeds = markers == candidate
        values = smooth[seeds]
        for _ in range(3):
            mean, std = float(values.mean()), max(60.0, float(values.std()))
            low, high = max(450, mean - 1.8 * std), mean + 1.8 * std
            grown = connected_from_seeds((smooth >= low) & (smooth <= high) | seeds, seeds)
            values = smooth[grown]
        overlaps += int(np.count_nonzero(grown & (labels > 0)))
        labels[grown & (labels == 0)] = candidate
        intervals.append([round(low, 1), round(high, 1)])
    labels = keep_seeded(labels, markers)
    save("confidence", "Confidence growth", "Adaptive region growing", labels, start,
         {"iterations": 3, "multiplier": 1.8, "min_std": 60, "intervals": intervals, "overlap_voxels": overlaps},
         "Seed-neighborhood mean/SD bands, re-estimated three times. Overlaps assigned anterior-first; bone leakage is possible.")

    start = time.perf_counter()
    competition = competitive_markers(smooth, config, 1)
    gradient = ndi.gaussian_gradient_magnitude(smooth, sigma=0.8)
    labels = segmentation.watershed(gradient, competition)
    labels[labels == 4] = 0
    labels = keep_seeded(labels, markers)
    save("watershed", "Marker watershed", "Gradient competition", labels, start,
         {"sigma_voxels": 0.8, "background_below": 450, "bone_seeds": len(config["bone_seeds_zyx"]), "compactness": 0},
         "Tooth and bone/background seeds compete across intensity gradients. Missing boundaries can still cause leakage.")
    del gradient, competition

    start = time.perf_counter()
    factor = 3
    coarse = smooth[::factor, ::factor, ::factor]
    competition = competitive_markers(coarse, config, factor)
    normalized = np.clip((coarse + 500) / 3000, 0, 1).astype(np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = segmentation.random_walker(
            normalized, competition, beta=90, mode="cg_j", tol=0.001,
            spacing=(spacing * factor,) * 3, copy=True,
        )
    labels = expand_labels(np.where(result == 4, 0, result), factor, image.shape)
    labels = keep_seeded(labels, markers)
    save("random-walker", "Random walker", "Seeded diffusion", labels, start,
         {"beta": 90, "solver": "cg_j", "tolerance": 0.001, "downsample_factor": factor},
         "Coarse-grid diffusion, expanded with nearest-neighbor labels. Small structures and boundaries are lost at 0.45 mm.",
         factor=factor, notices=[str(w.message) for w in caught])

    start = time.perf_counter()
    factor = 2
    coarse = smooth[::factor, ::factor, ::factor]
    seed = seed_markers(coarse.shape, config, factor)
    edge = segmentation.inverse_gaussian_gradient(coarse / 2000, alpha=150, sigma=1)
    labels_coarse = np.zeros(coarse.shape, np.uint8)
    for candidate in range(1, 4):
        initial = ndi.binary_dilation(seed == candidate, iterations=4)
        result = segmentation.morphological_geodesic_active_contour(
            edge, 45, init_level_set=initial, smoothing=1, threshold=0.5, balloon=1,
        )
        labels_coarse[(result > 0) & (coarse > 450) & (labels_coarse == 0)] = candidate
    labels = keep_seeded(expand_labels(labels_coarse, factor, image.shape), markers)
    save("active-contour", "Geodesic contour", "Edge-stopped surface growth", labels, start,
         {"iterations": 45, "smoothing": 1, "balloon": 1, "edge_threshold": 0.5, "alpha": 150, "downsample_factor": factor},
         "Small seeded surfaces inflate toward edges on a 0.30 mm grid. Weak edges leak; finite iterations may leave roots missing.",
         factor=factor)
    print("Experiments complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.config, args.out)
