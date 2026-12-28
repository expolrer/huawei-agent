import unittest

import numpy as np

from recovery import Rejected
from wine_tip_guide29 import (blend_guide_pose, contour_offset, contour_wrist_pose, guide_alignment,
                              guide_center_targets, pitch_guide_transition)


class TipGuideTest(unittest.TestCase):
    def test_pitch_preserves_contact_point_and_leave_transition_unchanged(self):
        pose = np.eye(4)
        point = np.array([.014, .010, .024])
        axis = np.array([1., 0., 0.])
        result = pitch_guide_transition(pose, point, axis, .66, -2.5)
        self.assertGreater(abs(result[1, 2]), .04)
        np.testing.assert_allclose(result[:3, :3] @ point + result[:3, 3], point)
        np.testing.assert_allclose(pitch_guide_transition(pose, point, axis, 1., -2.5), pose)

    def test_blend_preserves_proven_start_and_end_geometries(self):
        straight = np.eye(4)
        curved = np.eye(4)
        curved[:3, 3] = [.002, -.003, .001]
        np.testing.assert_array_equal(blend_guide_pose(straight, curved, .4), curved)
        np.testing.assert_allclose(blend_guide_pose(straight, curved, .65)[:3, 3], curved[:3, 3] / 2.)
        np.testing.assert_array_equal(blend_guide_pose(straight, curved, .9), straight)

    def test_turning_wrist_does_not_move_the_material_contact_off_the_contour(self):
        palm = np.eye(4)
        palm[:3, 3] = [.015, -.06, .1]
        anchor = np.array([0., -.013, .083])
        radial = np.array([0., -.013, 0.])
        tangent = np.array([1., 0., 0.])
        goal = contour_wrist_pose(palm, anchor, radial, tangent, .009, .5)
        local = anchor - palm[:3, 3]
        np.testing.assert_allclose(goal[:3, :3] @ local + goal[:3, 3],
                                   anchor + contour_offset(.009, radial, tangent))
        self.assertGreater(abs(goal[0, 1]), .05)

    def test_contact_contour_preserves_the_measured_radius(self):
        radial = np.array([0., -.013, 0.])
        tangent = np.array([1., 0., 0.])
        delta = contour_offset(.009, radial, tangent)
        self.assertAlmostEqual(delta[0], .009)
        self.assertAlmostEqual(np.linalg.norm(radial + delta), .013)
        self.assertGreater(delta[1], 0.)
        with self.assertRaises(Rejected):
            contour_offset(.013, radial, tangent)

    def test_guide_bias_uses_half_the_measured_finger_opening_difference(self):
        np.testing.assert_allclose(guide_center_targets(.039, .035), [.0025, .0035, .0045])
        self.assertEqual(guide_center_targets(.045, .025), [.005])
        np.testing.assert_allclose(guide_center_targets(.039, .022, limit=.011), [.009, .010, .011])
        with self.assertRaises(Rejected):
            guide_center_targets(float("nan"), .030)

    def test_contact_normal_sign_is_resolved_toward_the_bottle(self):
        lateral = np.array([1., 0., 0.])
        for sign in (-1., 1.):
            align, resist, z = guide_alignment([-.024, 0., .215], sign * lateral, np.eye(4), lateral)
            self.assertAlmostEqual(align, 1.)
            self.assertAlmostEqual(resist, 1.)
            self.assertAlmostEqual(z, .215)
        self.assertAlmostEqual(guide_alignment([.024, 0., .215], lateral, np.eye(4), lateral)[1], -1.)

    def test_non_radial_or_undefined_contact_is_not_support(self):
        lateral = np.array([1., 0., 0.])
        self.assertEqual(guide_alignment([-.024, 0., .215], [0., 0., 1.], np.eye(4), lateral)[0], 0.)
        with self.assertRaises(Rejected):
            guide_alignment([0., 0., .215], lateral, np.eye(4), lateral)
