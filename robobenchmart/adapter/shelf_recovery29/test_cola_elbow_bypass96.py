from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from full_shelf_recipe_close96 import avoid_observed_elbow_state, avoid_observed_tcp_state
from recovery import Rejected


class SyntheticFK:
    def compute_forward_kinematics(self, q):
        self.q = q.copy()

    def get_link_names(self):
        return ["tool", "elbow_flex_link"]

    def get_link_pose(self, index):
        m = np.eye(4)
        q = self.q
        if index == 0:
            m[:3, 3] = [q[0] + q[6], q[1], q[2]]
            m[:3, :3] = Rotation.from_rotvec(q[3:6]).as_matrix()
        else:
            m[0, 3] = q[0]
        return SimpleNamespace(to_transformation_matrix=lambda: m)


class ElbowBypassTest(unittest.TestCase):
    def setUp(self):
        self.route = np.zeros((121, 7))
        self.route[:, 1] = np.linspace(-.25, .25, len(self.route))
        model = SimpleNamespace(pinocchio_model=SyntheticFK(), move_group_link_id=0,
                                joint_limits=np.tile([-1., 1.], (7, 1)))
        self.checker = SimpleNamespace(pp=model, indices=np.arange(7), start=np.zeros(7),
                                       scene=SimpleNamespace(plan_from_slot=np.eye(4)))

    def test_elbow_can_change_without_changing_tool_pose_or_endpoints(self):
        paths = list(avoid_observed_elbow_state(self.checker, self.route, np.zeros(7)))
        self.assertEqual(len(paths), 2)
        for path, report in paths:
            np.testing.assert_allclose(path[:, 0] + path[:, 6], self.route[:, 0], atol=.00025)
            np.testing.assert_array_equal(path[[0, -1]], self.route[[0, -1]])
            self.assertGreater(report["elbow_displacement_m"], .09)
            self.assertGreaterEqual(report["candidate_minimum_distance_rad"], .025)

    def test_bypass_rejects_stop_near_the_final_grasp(self):
        with self.assertRaises(Rejected):
            list(avoid_observed_elbow_state(self.checker, self.route, self.route[-2]))

    def test_tcp_bypass_changes_height_and_returns_to_same_grasp(self):
        paths = list(avoid_observed_tcp_state(self.checker, self.route, np.zeros(7)))
        self.assertEqual(len(paths), 2)
        for path, report in paths:
            center = report["center_sample"]
            self.assertAlmostEqual(path[center, 2], report["lift_m"], delta=.00025)
            np.testing.assert_array_equal(path[[0, -1]], self.route[[0, -1]])
            np.testing.assert_allclose(path[:, 3:6], 0., atol=1e-6)
            self.assertGreaterEqual(report["tcp_minimum_distance_m"], .003)

    def test_wide_approach_starts_earlier_with_aisle_clearance(self):
        paths = list(avoid_observed_tcp_state(self.checker, self.route, np.zeros(7), wide=True))
        self.assertEqual(len(paths), 2)
        for path, report in paths:
            center = report["center_sample"]
            np.testing.assert_array_equal(path[[0, -1]], self.route[[0, -1]])
            self.assertLessEqual(report["first_sample"], center - 48)
            self.assertAlmostEqual(path[center, 1] - self.route[center, 1], -report["staged_retreat_m"], delta=.00025)
            self.assertAlmostEqual(path[center, 2], report["lift_m"], delta=.00025)
            self.assertGreaterEqual(report["tcp_minimum_distance_m"], .012)
