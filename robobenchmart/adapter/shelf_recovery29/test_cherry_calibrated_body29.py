import unittest

import numpy as np

from cherry_calibrated_body29 import check_visual_translation
from recovery import Rejected


class BodyCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.nominal = np.eye(4)
        self.family = np.stack([self.nominal.copy(), self.nominal.copy()])
        self.family[1, 1, 3] = -.001
        self.shift = np.array([.0005, .001, -.001])
        pose = self.nominal.copy()
        pose[:3, 3] = self.shift
        self.receipt = dict(original_hypotheses=2, calibrated_views=["wrist", "right_head"],
                            recenter=dict(status="visual_center_confirmed", uses_only_depth_cad=True,
                                          trajectory_recheck_required=True, pose_shelf=pose.tolist(),
                                          shift_shelf_m=self.shift.tolist(),
                                          scores={c: {"holdout": {"eligible": True}} for c in ("wrist", "right_head")}))

    def test_recenter_preserves_relative_pose_variation(self):
        center, family = check_visual_translation(self.receipt, self.nominal, self.family)
        np.testing.assert_allclose(center[:3, 3], self.shift)
        np.testing.assert_allclose(family[0] - family[1], self.family[0] - self.family[1])

    def test_calibrated_camera_validation_is_required(self):
        self.receipt["recenter"]["scores"]["right_head"]["holdout"]["eligible"] = False
        with self.assertRaises(Rejected):
            check_visual_translation(self.receipt, self.nominal, self.family)
