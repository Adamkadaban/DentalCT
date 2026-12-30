"""Synthetic detail/refinement tests for the dedicated compute environment."""

import unittest

import numpy as np
from scipy import ndimage as ndi

from build_details import refine_boundary, tooth_bounds
from export_pulp import associate_pulp


class DetailTests(unittest.TestCase):
    def test_pulp_association_preserves_unassigned_predictions(self):
        labels = np.zeros((12, 12, 20), np.uint8)
        labels[3:7, 3:7, 3:7] = 40
        labels[3:7, 3:7, 12:16] = 41
        pulp = np.zeros_like(labels)
        pulp[4, 4, 4] = 1
        pulp[4, 4, 13] = 1
        pulp[11, 11, 19] = 1
        candidates = [
            {"id": 1, "universal": 30, "model_label": 40},
            {"id": 2, "universal": 31, "model_label": 41},
        ]
        details = {n: {"origin_zyx": [0, 0, 0], "shape": list(labels.shape)} for n in (30, 31)}
        result = associate_pulp(pulp, labels, candidates, details, spacing=1, max_distance_mm=1.5)
        self.assertEqual(result[4, 4, 4], 1)
        self.assertEqual(result[4, 4, 13], 2)
        self.assertEqual(result[11, 11, 19], 239)
        np.testing.assert_array_equal(result > 0, pulp > 0)

    def test_refinement_uses_source_edge_without_overwriting_core_or_pulp(self):
        grid = np.indices((35, 35, 35)).astype(float) - 17
        radius = np.sqrt((grid ** 2).sum(axis=0))
        pulp = radius <= 2
        truth = (radius <= 10) & ~pulp
        original = (radius <= 11) & ~pulp
        image = np.where(radius <= 10, 1400, 300).astype(np.int16)
        image[pulp] = 100
        refined, params = refine_boundary(image, original, pulp, 0.15)
        self.assertFalse(refined[pulp].any())
        core = ndi.distance_transform_edt(original) * 0.15 > 0.45
        self.assertTrue(refined[core].all())
        allowed = original | (ndi.distance_transform_edt(~original) * 0.15 <= 0.45)
        self.assertFalse((refined & ~allowed).any())
        self.assertLess(np.count_nonzero(refined != truth), np.count_nonzero(original != truth))
        self.assertGreater(params["changed_voxels"], 0)

    def test_empty_interior_is_an_explicit_failure(self):
        image = np.zeros((9, 9, 9), np.int16)
        mask = np.zeros_like(image, dtype=bool)
        mask[4, 4, 4] = True
        with self.assertRaisesRegex(ValueError, "interior seed"):
            refine_boundary(image, mask, np.zeros_like(mask), 0.15)

    def test_roi_records_disconnected_fragments_and_clips_at_source_edges(self):
        labels = np.zeros((40, 40, 40), np.uint8)
        labels[1:12, 4:14, 5:15] = 41
        labels[5:8, 7:10, 8:11] = 76
        labels[35, 35, 35] = 41
        slices, metadata = tooth_bounds(labels, 41, 76, margin_voxels=3)
        self.assertEqual([(s.start, s.stop) for s in slices], [(0, 15), (1, 17), (2, 18)])
        self.assertEqual(metadata["other_component_voxels"], 1)


if __name__ == "__main__":
    unittest.main()
