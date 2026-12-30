# Local extraction lab

An earlier experiment for comparing ways to separate teeth from bone. The viewer doesn't need it.

After generating private experiment assets under `data/experiments/`, run
`npm install` and `python -m dentalct.lab` from the reference environment, then
open **http://127.0.0.1:8001**. The lab compares selectable surfaces with source
slice overlays, run parameters, and research links. It is an experimental
segmentation viewer, not a clinically validated tooth or canal detector.
`tools/segment_experiments.py` runs the seeded comparisons on a bounded crop;
`tools/predict_teeth.py` runs a separately downloaded public tooth checkpoint.
Run heavy processing on dedicated compute, not in the browser. Derived scan
assets remain in the git-ignored `data/` directory and are never deployed.

Select a tooth and choose **Native tooth detail** for original-resolution
source slices, a constrained boundary-refinement comparison, and independent
pulp overlays. Mandibular-canal overlays estimate the bony canal, not individual
nerves or vessels. The enamel/dentin preview is an adjustable intensity display,
not validated tissue segmentation. Native crops are read from `data/volume.npy`
on demand, bounded in size and checked against the exported source hash.
`tools/build_details.py`, `tools/predict_pulp.py`, and `tools/export_pulp.py`
prepare these private assets on dedicated compute.

The bundled browser models are produced from the public checkpoints with
`tools/export_onnx.py` (run on dedicated compute; see the script header). On a
GPU they run in the viewer's own WebGPU engine, `web/unet-gpu.mjs`; on the
processor they run in ONNX Runtime.
