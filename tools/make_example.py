"""Makes web/example/scan.nii.gz, the scan behind "Try an example": the jaws of an openly licensed CT.

  python tools/make_example.py <case 382 of MMDental, .nii.gz> web/example/scan.nii.gz

Then open it on the site, wait for the teeth, and keep what "Save results" gives as web/example/scan.dentalct.
Without that file, or after a change of the CT models, visitors would have to download the models first.
"""

import gzip
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, zoom

SPACING = 0.3  # mm
CROP = (slice(60, 582), slice(176, 546), slice(4, 304))  # both jaws, without the rest of the head

source, out = sys.argv[1:]
scan = nib.load(source)
part = np.asanyarray(scan.dataobj)[CROP].astype(np.float32)
size = np.array(scan.header.get_zooms()[:3], float)
part = zoom(gaussian_filter(part, 0.5 * (SPACING / size - 1) + 0.3), size / SPACING, order=1, grid_mode=True, mode="nearest")
part[part < -700] = -1000  # air
step = np.where(part < 300, 75, 24)  # Hounsfield units: finer steps would only store noise, most of all in soft tissue
part = (np.round(part / step) * step).astype(np.int16)
place = scan.affine.copy()
place[:3, 3] += place[:3, :3] @ ([c.start for c in CROP] + (SPACING / size - 1) / 2)
place[:3, :3] *= SPACING / size
image = nib.Nifti1Image(part, place)
image.header.set_xyzt_units("mm")
with gzip.GzipFile(out, "wb", 9, mtime=0) as f:
    f.write(image.to_bytes())
print(part.shape, "voxels,", round(Path(out).stat().st_size / 1e6, 1), "MB")
