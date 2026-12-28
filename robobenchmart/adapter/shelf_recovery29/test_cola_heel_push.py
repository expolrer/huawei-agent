import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cola_heel_push import inside_right_contact_tube, jaw_feedback_offset, probe_direction, signed_turn_evidence
from cola_planar_reposition import angle_to_aisle_sign, planar_pose
from recovery import Rejected


class HeelPadTest(unittest.TestCase):
    def test_oblique_preview_preserves_direction_and_bounds(self):
        horizontal = np.array([0., -1., 0.])
        np.testing.assert_array_equal(probe_direction(horizontal, 0.), horizontal)
        self.assertAlmostEqual(np.linalg.norm(probe_direction(horizontal, 30.)), 1.)
        self.assertAlmostEqual(probe_direction(horizontal, 30.)[2], .5)
        self.assertLess(probe_direction(horizontal, -15.)[2], 0.)
        with self.assertRaises(Rejected):
            probe_direction(horizontal, 45.)

    def test_opening_correction_is_contact_gated_slew_limited_and_bounded(self):
        drift = [0., .00009]
        self.assertEqual(jaw_feedback_offset(drift, 0., False), 0.)
        self.assertAlmostEqual(jaw_feedback_offset(drift, 0., True), -.000012)
        self.assertAlmostEqual(jaw_feedback_offset(drift, -.00006, True), -.00006375)
        self.assertAlmostEqual(jaw_feedback_offset([0., .00010], -.000075, True), -.00007225)
        with self.assertRaises(Rejected):
            jaw_feedback_offset([0., .000101], 0., True)

    def test_right_contact_tube_excludes_unchecked_jaw_poses(self):
        self.assertTrue(inside_right_contact_tube([-.00005, .00008]))
        self.assertFalse(inside_right_contact_tube([-.00005, -.000020]))
        self.assertFalse(inside_right_contact_tube([.000010, .00008]))
        self.assertFalse(inside_right_contact_tube([0., .000101]))

    def test_requires_a_measurable_turn_in_the_direction_of_the_aisle(self):
        a = np.eye(4)
        a[:3, :3] = Rotation.from_euler("y", -90, degrees=True).as_matrix()
        sign = angle_to_aisle_sign(a)
        for deg, expected in ((.12, True), (-.12, False), (.005, False), (.21, False)):
            b = planar_pose(a, .275, sign * deg, .5)
            self.assertEqual(signed_turn_evidence(a, b, .275)["moved_in_reviewed_direction"], expected)

    def test_detected_turn_cannot_mask_excessive_center_translation(self):
        a = np.eye(4)
        a[:3, :3] = Rotation.from_euler("y", -90, degrees=True).as_matrix()
        b = planar_pose(a, .275, angle_to_aisle_sign(a) * .1, .5, aisle_m=.00051)
        self.assertFalse(signed_turn_evidence(a, b, .275)["moved_in_reviewed_direction"])
