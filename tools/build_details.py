"""Export native tooth detail and explicitly unverified anatomy layers on compute."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy
import skimage
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from export_model import positioned_mesh
from pack_lab import pack
from segment_experiments import describe, write_mesh

PULP_COLOR = "#ef8f9a"
CANAL_COLOR = "#9cdb92"


def refine_boundary(image, mask, pulp, spacing, band_mm=0.45):
    """Adjust only a narrow boundary band; preserve model interior and pulp."""
    inside = ndi.distance_transform_edt(mask) * spacing
    outside = ndi.distance_transform_edt(~mask) * spacing
    core = inside > band_mm
    if not core.any():
        raise ValueError("No interior seed survives erosion; refinement would be unconstrained")
    allowed = mask | (outside <= band_mm)
    markers = np.zeros(mask.shape, np.uint8)
    markers[core] = 1
    markers[~allowed | pulp] = 2
    gray = image.astype(np.float32)
    gradient = ndi.gaussian_gradient_magnitude(gray, sigma=0.6)
    result = watershed(gradient, markers) == 1
    result &= allowed & ~pulp
    return result, {
        "band_mm": band_mm, "gradient_sigma_voxels": 0.6,
        "fixed_interior_voxels": int(core.sum()),
        "changed_voxels": int(np.count_nonzero(result != mask)),
        "added_voxels": int(np.count_nonzero(result & ~mask)),
        "removed_voxels": int(np.count_nonzero(mask & ~result)),
        "note": "Changes constrained to the original boundary band; not validated as more accurate.",
    }


def tooth_bounds(labels, tooth_label, pulp_label, margin_voxels=24):
    found = ndi.find_objects(((labels == tooth_label) | (labels == pulp_label)).astype(np.uint8))
    if not found or found[0] is None:
        raise ValueError(f"No tooth or pulp for label {tooth_label}")
    bounding = found[0]
    region = labels[bounding]
    components, count = ndi.label((region == tooth_label) | (region == pulp_label))
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    largest = int(sizes.argmax())
    local = ndi.find_objects((components == largest).astype(np.uint8))[0]
    origin = [max(0, outer.start + inner.start - margin_voxels) for outer, inner in zip(bounding, local)]
    end = [min(n, outer.start + inner.stop + margin_voxels) for outer, inner, n in zip(bounding, local, labels.shape)]
    shape = [stop - start for start, stop in zip(origin, end)]
    if np.prod(shape) > 8_000_000:
        raise ValueError(f"Native crop exceeds bounded size: {shape}")
    return tuple(slice(a, b) for a, b in zip(origin, end)), {
        "component_count": count,
        "other_component_voxels": int(sizes.sum() - sizes[largest]),
        "margin_voxels": margin_voxels,
    }


def anatomy_assets(source, candidates, directory, spacing, stride=1):
    output = np.zeros(source[::stride, ::stride, ::stride].shape, np.uint8)
    segments = []
    bounds = ndi.find_objects(source, max_label=77)
    definitions = [{
        "id": c["id"], "tooth_id": c["id"], "model_label": c["model_label"] + 35,
        "name": f"Predicted pulp space / #{c['universal']}", "kind": "pulp",
        "color": PULP_COLOR,
    } for c in candidates]
    definitions += [
        {"id": 240, "model_label": 3, "name": "Predicted left mandibular canal", "kind": "canal", "color": CANAL_COLOR},
        {"id": 241, "model_label": 4, "name": "Predicted right mandibular canal", "kind": "canal", "color": CANAL_COLOR},
    ]
    for definition in definitions:
        label = definition["model_label"]
        bbox = bounds[label - 1] if label <= len(bounds) else None
        if bbox is None:
            segments.append(dict(definition, mesh=None, voxels=0))
            continue
        mask = source[bbox] == label
        base = [s.start for s in bbox]
        mesh = positioned_mesh(mask, directory / f"anatomy-{definition['id']}.mesh", spacing, base, 1)
        output[source[::stride, ::stride, ::stride] == label] = definition["id"]
        segments.append(dict(definition, mesh=mesh, voxels=int(mask.sum())))
    output.tofile(directory / "anatomy.raw")
    return {
        "labels": "anatomy.raw", "segments": segments, "processing_spacing_mm": 0.5,
        "source": "Saved TotalSegmentator teeth checkpoint output, no new inference.",
        "warning": "Predicted pulp spaces are not a canal count. Mandibular canals are bone-based estimates, not directly imaged nerves or blood vessels.",
        "export_versions": {"numpy": np.__version__, "scipy": scipy.__version__, "skimage": skimage.__version__},
    }


def build(volume_path, labels_path, root):
    volume = np.load(volume_path, mmap_mode="r")
    labels = np.load(labels_path, mmap_mode="r")
    if volume.shape != labels.shape:
        raise ValueError("Source and model label geometry differ")
    overview_path = root / "overview" / "manifest.json"
    overview = json.loads(overview_path.read_text())
    spacing = 0.15
    source_spacing = overview["methods"][0]["parameters"]["spacing_mm"]
    if source_spacing != spacing:
        raise ValueError("This source export requires verified 0.15 mm isotropic geometry")
    candidates = overview["candidates"]
    overview["anatomy"] = anatomy_assets(labels, candidates, overview_path.parent, spacing, stride=4)
    model_method = overview["methods"][0]
    for candidate in candidates:
        start = time.perf_counter()
        number, tooth_label = candidate["universal"], candidate["model_label"]
        pulp_label = tooth_label + 35
        slices, roi_info = tooth_bounds(labels, tooth_label, pulp_label)
        source = labels[slices]
        image = np.ascontiguousarray(volume[slices], dtype="<i2")
        origin = [s.start for s in slices]
        directory = root / "details" / f"tooth-{number}"
        directory.mkdir(parents=True, exist_ok=True)
        mask = source == tooth_label
        native_labels = np.where(mask, candidate["id"], 0).astype(np.uint8)
        native_labels.tofile(directory / "learned.raw")
        detail_candidate = dict(candidate, detail_manifest=f"details/tooth-{number}/manifest.json")
        config = {"spacing_mm": spacing, "candidates": [detail_candidate]}
        segments = describe(native_labels, config)
        segments[0]["mesh"] = write_mesh(mask, directory / "learned.mesh", spacing, step=1)
        baseline = dict(model_method, labels="learned.raw", segments=segments)
        baseline["name"] = "Original model boundary"
        baseline["note"] = "Original 0.50 mm prediction on native 0.15 mm source slices. Mesh sampling is 0.15 mm, without smoothing; this does not restore model detail."
        refined, parameters = refine_boundary(image, mask, source == pulp_label, spacing)
        refined_labels = np.where(refined, candidate["id"], 0).astype(np.uint8)
        refined_labels.tofile(directory / "refined.raw")
        refined_segments = describe(refined_labels, config)
        refined_segments[0]["mesh"] = write_mesh(refined, directory / "refined.mesh", spacing, step=1)
        refinement = {
            "id": "refined", "name": "Native edge refinement", "family": "Source-guided refinement",
            "status": "completed", "labels": "refined.raw", "segments": refined_segments,
            "processing_spacing_mm": spacing, "seconds": round(time.perf_counter() - start, 2),
            "parameters": parameters, "merged_seeds": [],
            "note": "Native-image gradient watershed adjusts a narrow band around the model boundary. Interior seeds and existing pulp exclusions stay fixed. A sharper boundary is not evidence of greater anatomical accuracy.",
            "warnings": ["Unvalidated refinement; compare original pixels and both boundaries. This does not refine the pulp or recover hidden canals."],
        }
        context = write_mesh((source == 1) | (source == 2), directory / "context.mesh", spacing, step=2)
        anatomy = anatomy_assets(source, [detail_candidate], directory, spacing)
        inside_values = image[mask]
        threshold = int(np.percentile(inside_values, 80))
        manifest = {
            "schema": 1, "kind": "tooth-detail", "tooth": number,
            "shape": list(image.shape), "spacing_mm": spacing, "origin_zyx": origin,
            "native_source_shape": list(volume.shape),
            "native_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "volume": f"/native/tooth-{number}.raw", "axes": overview["axes"],
            "candidates": [detail_candidate], "bone_seeds_zyx": [],
            "methods": [baseline, refinement], "context": context, "anatomy": anatomy,
            "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "skimage": skimage.__version__}, "roi": roi_info,
            "intensity_preview": {
                "threshold": threshold, "rule": "80th percentile within the original tooth prediction",
                "warning": "Enamel-like / dentin-like colors are relative intensity bands, not tissue segmentation. CBCT values are not calibrated HU.",
            },
            "context_note": "Nearby jaw mask from the coarse model; cropped to this tooth's source region.",
            "seed_note": "Native 0.15 mm source pixels. Tooth/pulp/canal model predictions remain 0.50 mm. The alternative tooth boundary uses native gradients; neither method is expert-verified.",
            "limitations": [
                "No expert ground truth, disease interpretation, canal count, or surgical-risk assessment.",
                "Native source sampling is not a guarantee of effective anatomical resolution.",
                "ROI centers the largest predicted tooth/pulp component with a fixed source margin.",
                "Pulp and mandibular canal layers remain coarse model predictions.",
                "Intensity bands are exploratory; enamel, dentin and cementum are not independently validated.",
            ],
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
        pack(directory)
        candidate["detail_manifest"] = detail_candidate["detail_manifest"]
        print(f"Tooth {number}: {image.shape}; changed {parameters['changed_voxels']} voxels", flush=True)
    overview_path.write_text(json.dumps(overview, indent=2))
    pack(overview_path.parent)
    posterior_path = root / "posterior" / "manifest.json"
    posterior = json.loads(posterior_path.read_text())
    for candidate, number in zip(posterior["candidates"], (30, 31, 32)):
        base = next(c for c in candidates if c["universal"] == number)
        candidate.update({key: base[key] for key in ("universal", "model_label", "detail_manifest")})
    slices = tuple(slice(a, a + n) for a, n in zip(posterior["origin_zyx"], posterior["shape"]))
    posterior["anatomy"] = anatomy_assets(labels[slices], posterior["candidates"], posterior_path.parent, spacing)
    posterior_path.write_text(json.dumps(posterior, indent=2))
    pack(posterior_path.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("volume", "labels", "root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    build(args.volume, args.labels, args.root)
