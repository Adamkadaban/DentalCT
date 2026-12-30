"""Run TAPSeg's released binary pulp checkpoint using its documented pipeline.

Run on dedicated compute with network access disabled after dependencies and
the public checkpoint are downloaded. Input is a ZYX array in DICOM LPS axes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import nibabel as nib
import numpy as np

from predict_teeth import source_image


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
    dataset = json.loads((args.model / "dataset.json").read_text())
    if dataset["labels"] != {"background": 0, "pulp": 1}:
        raise ValueError("This runner expects the released binary pulp model")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    volume = np.load(args.volume, mmap_mode="r")
    original = source_image(volume, args.spacing, args.origin_lps)
    path = args.out / "scan_0000.nii.gz"
    nib.save(original, path)
    predictor = nnUNetPredictor(
        tile_step_size=1.0, use_gaussian=True, use_mirroring=False,
        perform_everything_on_device=False, device=torch.device("cpu"),
        verbose=False, verbose_preprocessing=False, allow_tqdm=False,
    )
    start = time.perf_counter()
    predictor.initialize_from_trained_model_folder(
        str(args.model), use_folds=("all",), checkpoint_name="checkpoint_best.pth",
    )
    predictor.predict_from_files(
        [[str(path)]], [str(args.out / "prediction")],
        save_probabilities=False, overwrite=True,
        num_processes_preprocessing=1, num_processes_segmentation_export=1,
    )
    elapsed = time.perf_counter() - start
    predicted = nib.load(args.out / "prediction.nii.gz")
    if predicted.shape != original.shape or not np.allclose(predicted.affine, original.affine, atol=1e-4):
        raise ValueError("Pulp prediction geometry does not match the source")
    labels = np.asanyarray(predicted.dataobj).transpose(2, 1, 0).astype(np.uint8)
    if not labels.any() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Empty or invalid binary pulp prediction")
    np.save(args.out / "labels.npy", labels)
    digest = hashlib.sha256()
    with (args.model / "fold_all" / "checkpoint_best.pth").open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    metadata = {
        "name": "TAPSeg pulp", "coverage": "Full source scan",
        "checkpoint_sha256": digest.hexdigest(), "seconds": round(elapsed, 2),
        "processing_spacing_mm": list(predictor.configuration_manager.spacing),
        "source_spacing_mm": args.spacing, "source_shape": list(volume.shape),
        "source_affine_ras": original.affine.tolist(),
        "configuration": predictor.configuration_manager.configuration,
        "fold": "all", "tta": False, "tile_step_size": 1.0,
        "torch": torch.__version__, "nnunetv2": version("nnunetv2"),
        "voxels": int(labels.sum()), "dataset_labels": dataset["labels"],
        "warning": "Independent binary pulp-space prediction, not expert anatomy or a canal count.",
    }
    (args.out / "inference.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({key: value for key, value in metadata.items() if key != "configuration"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
