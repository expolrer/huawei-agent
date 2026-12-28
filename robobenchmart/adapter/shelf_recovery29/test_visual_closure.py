import unittest

import numpy as np

from visual_closure import EncoderLimitedClose, PadEnvelope, bounded_mimic_close, cola_visual_grasp_candidates, measure_pad_envelope


class VisualClosureTests(unittest.TestCase):
    def test_alternates_use_observed_body_and_omit_previous_grip(self):
        observed = np.linspace(0., .25, 300)
        points = np.c_[observed, np.zeros((len(observed), 2))]
        args = (np.zeros(3), np.array([1., 0., 0.]), .038, .27, points)
        first = list(cola_visual_grasp_candidates(*args))
        changes = list(cola_visual_grasp_candidates(*args, alternate_contacts=True))
        key = lambda row: (row["offset_m"], row["angle_deg"], row["body_lean_deg"], row["tool_roll_deg"], row["jaw_side"])
        previous = (-.095, -56., 0., 10., 1.)
        self.assertIn(previous, {key(row) for row in first})
        self.assertNotIn(previous, {key(row) for row in changes})
        self.assertGreater(len({row["offset_m"] for row in changes}), 2)
        self.assertEqual(list(cola_visual_grasp_candidates(*args[:4], np.empty((0, 3)), alternate_contacts=True)), [])

    def test_catalog_midline_sign_and_invariance(self):
        angles = np.linspace(0., 2 * np.pi, 72, endpoint=False)
        ring = np.c_[np.zeros(len(angles)), .018 * np.cos(angles), .018 * np.sin(angles)]
        pose = np.eye(4)
        pose[:3, :3] = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]
        # Catalog ring axis is its local z axis.
        ring = ring[:, [1, 2, 0]]
        pose[1, 3] = -.0025
        result = measure_pad_envelope(ring, pose, np.arange(0., 360., 15.))
        self.assertAlmostEqual(result.center_m, -.0025, places=9)
        np.testing.assert_allclose(result.contact_range_m, [.0155, .0205], atol=1e-8)

    def test_missing_pad_surface_is_not_a_contact_estimate(self):
        with self.assertRaises(ValueError):
            measure_pad_envelope(np.zeros((4, 3)), np.eye(4), [0.])

    def test_verified_replay_parameters_keep_original_hand_output_safe(self):
        envelope = PadEnvelope((-.000077, .000773), .000349, (.03534773, .03689301))
        previous = (.047855749 - .02) / .03
        jaw = bounded_mimic_close(envelope, previous, [.047856, .047856], .05)
        positions = .02 + .03 * jaw
        self.assertEqual(len(jaw), 53)
        self.assertAlmostEqual(jaw[0], previous, places=10)
        self.assertAlmostEqual(positions[-1], .03479773, places=10)
        self.assertLessEqual(np.max(-np.diff(positions)), .00035 + 1e-12)
        np.testing.assert_allclose(jaw[-14:], jaw[-1])

    def test_rejects_off_center_or_unsettled_gripper(self):
        centered = PadEnvelope((-.0002, .0004), .0001, (.035, .036))
        shifted = PadEnvelope((.0011, .0016), .0012, (.035, .036))
        with self.assertRaises(ValueError):
            bounded_mimic_close(centered, 1., [.046, .05], .05)
        with self.assertRaises(ValueError):
            bounded_mimic_close(shifted, 1., [.05, .05], .05)

    def test_encoder_close_slowly_latches_at_bilateral_deflection(self):
        close = EncoderLimitedClose((.047855749 - .02) / .03, [[.0385, .0385], [.0375, .0375], [.0375, .0375]], .05)
        for _ in range(150):
            old = close.position_m
            readings = np.maximum(old + .00008, [.0386, .03855])
            _, latched = close.advance(readings)
            if old <= close.slow_mark_m:
                self.assertLessEqual(old - close.position_m, .00005 + 1e-12)
            if latched:
                break
        self.assertTrue(latched)
        self.assertAlmostEqual(close.position_m, .0379)
        action, _ = close.advance(readings)
        self.assertAlmostEqual(.02 + .03 * action, .0379)

    def test_encoder_close_stops_on_single_pad_at_bracket_floor(self):
        close = EncoderLimitedClose(1., [[.0385, .0385]] * 3, .05)
        with self.assertRaisesRegex(ValueError, "no bilateral encoder deflection"):
            for _ in range(160):
                close.advance([max(close.position_m, .03825), close.position_m])

    def test_encoder_close_rejects_excessive_deflection(self):
        close = EncoderLimitedClose(1., [[.0385, .0385]] * 3, .05)
        with self.assertRaisesRegex(ValueError, "exceeded"):
            close.advance([.049, .052])


if __name__ == "__main__":
    unittest.main()
