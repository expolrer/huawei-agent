import unittest

import numpy as np

from yogurt_front_head_refit import compare_independent


def fit(x, y, z=1.38, axis=(0., 0., 1.)):
    return dict(origin_m=[x, y, z], upright=axis)


class FrontHeadRefitTests(unittest.TestCase):
    def test_target_needs_head_witness_in_addition_to_fixed_wrist(self):
        result = compare_independent(fit(1.003, -.2), None, fit(1., -.2))
        self.assertEqual(result["missing"], ["head"])
        self.assertFalse(result["motion_authorized"])

    def test_wrist_and_head_verify_displacement_without_authorizing_motion(self):
        result = compare_independent(fit(1.003, -.2015), fit(1.0032, -.2014), fit(1., -.2))
        self.assertEqual(result["status"], "head_and_wrist_confirm_same_front_geometry")
        np.testing.assert_allclose(result["median_origin_delta_m"], [.0031, -.00145, 0.], atol=1e-8)
        self.assertFalse(result["motion_authorized"])

    def test_shift_or_rotation_disagreement_rejects_replacement(self):
        for alternate in (fit(1.007, -.2), fit(1.003, -.2, axis=(.1, 0., np.sqrt(.99)))):
            with self.subTest(alternate=alternate):
                result = compare_independent(fit(1.003, -.2), alternate, fit(1., -.2))
                self.assertEqual(result["status"], "head_wrist_disagree")
