import unittest

import numpy as np

from cherry_body_support29 import body_proposals, contact_witness, ideal_support_set, righting_axis, vertical_touch_correction
from radial_pose import RadialProfile
from recovery import Rejected


class BodySupportTest(unittest.TestCase):
    def setUp(self):
        self.pose = np.array([[0., 0., 1., 0.], [1., 0., 0., 0.], [0., 1., 0., .03], [0., 0., 0., 1.]])
        self.model = RadialProfile(np.linspace(0., .12, 65), np.full(65, .03))
        self.support = ideal_support_set(self.pose, self.model.support_points(96))
        self.candidate = next(body_proposals(self.pose, self.model, self.support))

    def test_support_set_moves_toward_base_for_cap_up(self):
        np.testing.assert_allclose(righting_axis(self.pose), [0., -1., 0.])
        self.assertTrue(np.all(self.support[:, 0] < .018))

    def check(self, point, normal, depth=.0002, tip=.031):
        return contact_witness(point, normal, self.candidate["drive"], self.pose, self.support, .12, depth, tip)

    def test_cap_side_underbody_has_positive_lever(self):
        for sign in (-1., 1.):
            ev, passed = self.check(self.candidate["aim"], sign * self.candidate["drive"])
            self.assertTrue(passed)
            self.assertGreater(ev["minimum_righting_lever_m"], .006)
        self.assertFalse(self.check(self.candidate["aim"], self.candidate["drive"], depth=.0008)[1])

    def test_rim_and_top_contacts_are_rejected(self):
        top = self.candidate["aim"].copy()
        top[2] = .06 - top[2]
        self.assertFalse(self.check(top, [0., -.9, .43])[1])
        rim = self.candidate["aim"].copy()
        rim[0] = .119
        self.assertFalse(self.check(rim, [1., 0., 0.])[1])

    def test_raised_palm_decouples_wrist_pitch_from_upward_drive(self):
        raised = next(body_proposals(self.pose, self.model, self.support, raised_palm=True))
        np.testing.assert_allclose(raised["aim"], self.candidate["aim"])
        np.testing.assert_allclose(raised["drive"], self.candidate["drive"])
        self.assertLess(raised["orientation"][2, 2], 0.)
        self.assertGreater(raised["drive"][2], 0.)
        self.assertAlmostEqual(np.linalg.det(raised["orientation"]), 1.)

    def test_feedback_only_lowers_for_consistent_high_touch(self):
        witness = dict(contact_shelf_m=[0., 0., .610], upward_normal=-.1)
        row = dict(aim=[0., 0., .600], branches=[dict(nominal_touch=dict(witnesses=[witness]))])
        self.assertAlmostEqual(vertical_touch_correction(row), .010)
        witness["upward_normal"] = .1
        with self.assertRaises(Rejected):
            vertical_touch_correction(row)
