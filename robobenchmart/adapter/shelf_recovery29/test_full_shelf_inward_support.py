from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from full_shelf_inward_support import lower_contact_goal, verify_slide
from full_shelf_supported_pivot import inward_roll_from_depth
from recovery import Rejected


class SlideSweepTest(unittest.TestCase):
    def test_inward_roll_keeps_the_observed_foot_contact_point_fixed(self):
        origin = np.array([.1, -.26, .58])
        axis = np.array([0., 0., 1.])
        payload, _, foot = inward_roll_from_depth(origin, axis, .035, 1.)
        new_origin, new_axis, outward = payload(1.)
        self.assertGreater(new_axis[1], 0.)
        np.testing.assert_allclose(new_origin + .035 * outward, foot)
    def setUp(self):
        self.fit = dict(origin_m=[.3, -.25, .58], upright=[0., 0., 1.])
        self.plan = dict(planned_inward_slide_m=.003, arm_path=np.zeros((25, 7)),
                         chosen=dict(upward_relief_m=.00045, gain=1.))
        self.checker = SimpleNamespace(label="bottle", world=object(), start=np.zeros(9), indices=np.arange(7),
                                       scene=SimpleNamespace(contacts=Mock(return_value=[])), place=Mock())

    @patch("full_shelf_inward_support.planner_contacts", return_value={("bottle", "gripper_link"): .0003})
    def test_sweep_carries_each_sensor_hypothesis_inward(self, contacts):
        rows = verify_slide(self.checker, self.fit, self.plan)
        self.assertEqual([r["lateral_mm"] for r in rows], [0, 1, -1])
        self.assertEqual(contacts.call_count, 75)
        terminal = self.checker.place.call_args_list[-1].args[0]
        np.testing.assert_allclose(terminal[:3, 3], [.299, -.247, .58045])

    @patch("full_shelf_inward_support.planner_contacts", return_value={("arm", "neighbor"): .0001})
    def test_sweep_rejects_new_arm_contact(self, _):
        with self.assertRaisesRegex(Rejected, "introduces arm contact"):
            verify_slide(self.checker, self.fit, self.plan)

    def test_lowering_follows_the_wider_bottle_shoulder(self):
        model = SimpleNamespace(z=[0., .2, .24, .3], radius=[.037, .037, .025, .015])
        palm = np.eye(4)
        palm[:3, 3] = [.3, -.27, .82]
        goal = lower_contact_goal(palm, np.array([0., 0., 1.]), np.array([0., -1., 0.]), .24, .02, model)
        np.testing.assert_allclose(goal[:3, 3], [.3, -.276, .8])
        np.testing.assert_array_equal(goal[:3, :3], palm[:3, :3])


if __name__ == "__main__":
    unittest.main()
