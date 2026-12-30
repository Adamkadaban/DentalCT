"""Run the public teeth checkpoint directly, without telemetry or crop models.

The origin argument is the first source voxel's DICOM ImagePositionPatient,
in LPS millimeters. Input voxels have ZYX order, increasing L/P/S respectively.
Run inference on dedicated compute with network access disabled.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output


def source_image(volume, spacing, origin_lps):
    affine = np.diag([-spacing, -spacing, spacing, 1.0])
    affine[:3, 3] = np.array(origin_lps) * [-1, -1, 1]
    return nib.Nifti1Image(volume.transpose(2, 1, 0), affine)


def source_order_labels(predicted, original, model_input=None):
    expected = model_input if model_input is not None else nib.as_closest_canonical(original)
    if predicted.shape != expected.shape or not np.allclose(predicted.affine, expected.affine, atol=1e-4):
        raise ValueError("Prediction geometry differs from the model input")
    if model_input is not None:
        # Resize the hard labels, not 78 full-resolution probability volumes.
        aligned = resample_from_to(predicted, (original.shape, original.affine), order=0)
        return np.asanyarray(aligned.dataobj).transpose(2, 1, 0)
    transform = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(predicted.affine),
        nib.orientations.io_orientation(original.affine),
    )
    return nib.orientations.apply_orientation(np.asanyarray(predicted.dataobj), transform).transpose(2, 1, 0)


def main():
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spacing", type=float, required=True)
    parser.add_argument("--origin-lps", type=float, nargs=3, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    volume = np.load(args.volume, mmap_mode="r")
    original = source_image(volume, args.spacing, args.origin_lps)
    canonical = nib.as_closest_canonical(original)
    model_input = resample_to_output(canonical, voxel_sizes=(0.5, 0.5, 0.5), order=1)
    input_file = args.out / "scan_0000.nii.gz"
    nib.save(model_input, input_file)
    start = time.perf_counter()
    predictor = nnUNetPredictor(
        tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
        perform_everything_on_device=False, device=torch.device("cpu"),
        verbose=False, verbose_preprocessing=False, allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(args.model), use_folds=(0,), checkpoint_name="checkpoint_final.pth",
    )
    predictor.predict_from_files(
        [[str(input_file)]], [str(args.out / "prediction")],
        save_probabilities=False, overwrite=True,
        num_processes_preprocessing=1, num_processes_segmentation_export=1,
    )
    elapsed = time.perf_counter() - start
    predicted = nib.load(args.out / "prediction.nii.gz")
    labels = source_order_labels(predicted, original, model_input)
    if labels.shape != volume.shape or not labels.any():
        raise ValueError("Model produced empty or incorrectly shaped labels")
    np.save(args.out / "labels.npy", labels.astype(np.uint8))
    metadata = {
        "seconds": round(elapsed, 2), "spacing_mm": args.spacing,
        "origin_lps_mm": args.origin_lps, "original_affine_ras": original.affine.tolist(),
        "canonical_affine_ras": canonical.affine.tolist(),
        "model_input_affine_ras": model_input.affine.tolist(),
        "model_input_shape": list(model_input.shape),
        "input_resampling": "linear to 0.50 mm; hard labels returned by nearest neighbor",
        "model": args.model.name, "checkpoint": "checkpoint_final.pth",
        "fold": 0, "tta": False, "device": "cpu", "threads": 4,
        "torch": torch.__version__, "network_namespace": os.readlink("/proc/self/ns/net"),
        "labels": {int(i): int(n) for i, n in zip(*np.unique(labels, return_counts=True))},
    }
    (args.out / "inference.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
