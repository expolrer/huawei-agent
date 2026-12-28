import unittest

import numpy as np

from run_depth_grasp_observation_probe import ObservationRejected, require_live_start


class ObservationStartTest(unittest.TestCase):
    def setUp(self):
        self.frame = {"state": np.zeros(8)}
        for side in ("head", "wrist"):
            self.frame.update({
                side + "_depth_raw_mm": np.full((2, 2), 1200, dtype=np.uint16),
                side + "_cam2world_gl": np.eye(4),
                side + "_intrinsic_cv": np.eye(3),
            })
        self.archive = {k: np.asarray([v.copy()]) for k, v in self.frame.items()}

    def test_arrival_requires_matching_raw_views_and_state(self):
        require_live_start(self.frame, self.archive)
        self.frame["wrist_depth_raw_mm"][0, 0] = 1199
        with self.assertRaisesRegex(ObservationRejected, "raw depth.*wrist"):
            require_live_start(self.frame, self.archive)

    def test_nan_and_wrong_camera_transform_reject(self):
        self.frame["state"][7] = np.nan
        with self.assertRaisesRegex(ObservationRejected, "eight-channel"):
            require_live_start(self.frame, self.archive)
        self.frame["state"][7] = 0
        self.frame["head_cam2world_gl"][2, 3] = .003
        with self.assertRaisesRegex(ObservationRejected, "calibration"):
            require_live_start(self.frame, self.archive)
