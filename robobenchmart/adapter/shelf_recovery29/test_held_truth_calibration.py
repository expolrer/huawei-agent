import unittest
from io import BytesIO

import numpy as np

from held_truth_calibration import compare_centers
from post_close import CAMERAS, integer_mm_midpoint_frame


class IntegerDepthMidpointTest(unittest.TestCase):
    def corrected_frame(self, depth):
        data = BytesIO()
        np.savez(data, **{camera + "_depth_m": depth for camera in CAMERAS})
        data.seek(0)
        with np.load(data) as source:
            result = integer_mm_midpoint_frame(source)
            for camera in CAMERAS:
                np.testing.assert_array_equal(source[camera + "_depth_m"], depth)
        return result

    def test_shifts_only_valid_samples_to_the_middle_of_their_bins(self):
        result = self.corrected_frame(np.array([0., -1., 1.001, .327], dtype=np.float32))
        for camera in CAMERAS:
            np.testing.assert_allclose(result[camera + "_depth_m"], [0., -1., 1.0015, .3275])

    def test_rejects_interpolated_depth(self):
        with self.assertRaisesRegex(ValueError, "noninterpolated"):
            self.corrected_frame(np.array([0., 1.0015]))


class HeldTruthCalibrationTest(unittest.TestCase):
    def test_synchronized_error_is_from_the_model_center_not_the_actor_origin(self):
        axis_frame = dict(status="render_frame_verified", center_actor_m=[0., 0., .075])
        captures = []
        for i, y in enumerate((-.2, -.19999, -.20001)):
            t = np.eye(4)
            t[:3, 3] = [1.1, y, 1.4]
            captures.append(dict(frame=f"obs_{i}.npz", actor_shelf=t.tolist()))
        report = compare_centers([1.1, -.1997, 1.475], [0., 0., 1.], axis_frame, captures)
        self.assertEqual(report["status"], "synchronized_absolute_depth_observed")
        self.assertAlmostEqual(report["peak_absolute_depth_error_m"], .00031)
        self.assertAlmostEqual(report["center_motion_across_captures_m"], .00002)
        self.assertFalse(report["motion_authorized"])
        self.assertFalse(report["absolute_calibration_certified"])

    def test_unverified_mesh_frame_does_not_produce_a_calibration_bound(self):
        report = compare_centers([0., 0., 0.], [0., 0., 1.], {"status": "render_frame_not_verified"}, [])
        self.assertEqual(report["status"], "no_synchronized_absolute_depth_audit")
        self.assertNotIn("peak_absolute_depth_error_m", report)
