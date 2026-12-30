"""Synthetic geometry/segmentation checks, run in the compute environment."""

import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from predict_teeth import source_image, source_order_labels
from segment_experiments import threshold_islands, write_mesh


class SegmentationTests(unittest.TestCase):
    def test_shared_island_is_reported_not_artificially_split(self):
        image = np.zeros((12, 12, 12), np.float32)
        image[2:10, 2:10, 2:10] = 1000
        seeds = np.zeros(image.shape, np.uint8)
        seeds[3, 3, 3] = 1
        seeds[8, 8, 8] = 2
        result, merged = threshold_islands(image, seeds, 650)
        self.assertEqual(merged, [[1, 2]])
        self.assertEqual(set(np.unique(result)), {0, 1})
        self.assertEqual(np.count_nonzero(result), 8 ** 3)

    def test_mesh_preserves_voxel_axes_and_spacing(self):
        mask = np.zeros((12, 14, 16), bool)
        mask[2:7, 3:9, 5:12] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "surface.mesh"
            descriptor = write_mesh(mask, path, 0.15, step=1)
            data = path.read_bytes()
            vertices, faces = np.frombuffer(data[:8], dtype="<u4")
            points = np.frombuffer(data, dtype="<f4", count=int(vertices) * 3, offset=8).reshape(-1, 3)
            np.testing.assert_allclose(points.min(axis=0), np.array([4.5, 2.5, 1.5]) * 0.15, atol=1e-6)
            np.testing.assert_allclose(points.max(axis=0), np.array([11.5, 8.5, 6.5]) * 0.15, atol=1e-6)
            self.assertEqual(len(data), 8 + int(vertices) * 12 + int(faces) * 12)
            self.assertEqual(descriptor["triangles"], faces)

    def test_lps_ras_roundtrip_keeps_laterality(self):
        original_array = np.arange(5 * 6 * 7, dtype=np.int16).reshape(5, 6, 7)
        original = source_image(original_array, 0.15, [-40.5, -40.5, -19.5])
        self.assertEqual(nib.aff2axcodes(original.affine), ("L", "P", "S"))
        canonical = nib.as_closest_canonical(original)
        self.assertEqual(nib.aff2axcodes(canonical.affine), ("R", "A", "S"))
        aligned = source_order_labels(canonical, original)
        np.testing.assert_array_equal(aligned, original_array)
        shifted_affine = canonical.affine.copy()
        shifted_affine[0, 3] += 1
        shifted = nib.Nifti1Image(np.asanyarray(canonical.dataobj), shifted_affine)
        with self.assertRaisesRegex(ValueError, "geometry"):
            source_order_labels(shifted, original)

    def test_coarse_model_labels_return_to_source_grid(self):
        source = source_image(np.zeros((9, 9, 9), np.int16), 0.25, [-1, -1, -1])
        coarse = nib.Nifti1Image(np.zeros((5, 5, 5), np.uint8), np.array([
            [0.5, 0, 0, -1], [0, 0.5, 0, -1], [0, 0, 0.5, -1], [0, 0, 0, 1],
        ]))
        data = np.zeros(coarse.shape, np.uint8)
        data[4, 2, 2] = 41
        predicted = nib.Nifti1Image(data, coarse.affine)
        labels = source_order_labels(predicted, source, coarse)
        self.assertEqual(labels.shape, (9, 9, 9))
        self.assertEqual(labels[4, 4, 0], 41)
        self.assertEqual(labels[4, 4, 8], 0)
        self.assertEqual(set(np.unique(labels)), {0, 41})


if __name__ == "__main__":
    unittest.main()
