import json
import unittest

import numpy as np

from cherry_standoff_depth29 import angle_at, ray_score, recenter_from_training, shelf_bias, signed_exclusion


class StandoffDepthTest(unittest.TestCase):
    def test_shelf_bias_accepts_positive_quantization(self):
        observed = np.full(100, .42)
        near = np.ones(100, dtype=bool)
        result = shelf_bias(observed, observed + .0005, near)
        self.assertTrue(result["calibrated"])
        self.assertAlmostEqual(result["bias_m"], .0005)
        self.assertFalse(shelf_bias(observed, observed - .001, near)["calibrated"])

    def test_missing_rays_or_shift_cannot_qualify(self):
        select = np.ones(20, dtype=bool)
        self.assertTrue(ray_score(np.full(20, .0004), select)["eligible"])
        self.assertFalse(ray_score(np.full(20, .001), select)["eligible"])
        errors = np.r_[np.full(2, np.nan), np.full(18, .0004)]
        self.assertFalse(ray_score(errors, select)["eligible"])

    def test_recenter_does_not_reselect_on_failed_holdout(self):
        class Model:
            def support_points(self, _):
                return np.zeros((3, 3))

        def score(pose, cameras):
            distance = np.linalg.norm(pose[:3, 3] - [0, .0015, 0])
            fit = dict(eligible=True, p90_abs_m=distance, median_m=0.)
            valid = dict(eligible=bool(distance > 0.))
            return {camera: dict(fit=fit, holdout=valid, band=valid) for camera in cameras}

        result = recenter_from_training(np.eye(4), Model(), 0., ["wrist", "head"], score)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["status"], "visual_center_not_confirmed")
        np.testing.assert_allclose(result["shift_shelf_m"], [0, .0015, 0])

    def test_contradiction_needs_margin_and_agreement_on_both_splits(self):
        cut = np.ones(24, dtype=bool)
        fit = ray_score(np.full(24, .0014), cut)
        self.assertEqual(signed_exclusion(dict(fit=fit, holdout=fit)), 1)
        self.assertEqual(signed_exclusion(dict(fit=fit, holdout=ray_score(np.zeros(24), cut))), 0)
        self.assertAlmostEqual(angle_at(np.zeros(3), np.eye(3)[0], np.eye(3)[1]), 90.)
