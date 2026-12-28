import unittest

import numpy as np

from cola_neck_detour import measured_neck_waypoints, neck_waypoints
from recovery import Rejected


class NeckDetourTest(unittest.TestCase):
    def test_retreat_precedes_axial_approach_and_retains_net_clearance(self):
        axis = np.array([-.98, .15, .002])
        p = neck_waypoints(axis, 30, 14, 5)
        np.testing.assert_allclose(p[1], [0., -.014, .005])
        self.assertAlmostEqual(np.linalg.norm(p[2] - p[1]), .030)
        self.assertGreater((p[2] - p[1]) @ axis, 0.)
        np.testing.assert_allclose(p[3] - p[2], [0., .011, 0.])
        with self.assertRaises(Rejected):
            neck_waypoints(axis, 54, 14, 5)

    def test_measured_wrist_reverse_can_only_withdraw_up_and_outward(self):
        axis = np.array([-.98, .15, .0])
        forward = np.array([.10, .59, -.80])
        p = measured_neck_waypoints(axis, forward, 18, 22, "reverse_tool")
        self.assertAlmostEqual(np.linalg.norm(p[1]), .022)
        self.assertLess(p[1, 1], 0.)
        self.assertGreater(p[1, 2], 0.)
        with self.assertRaises(Rejected):
            measured_neck_waypoints(axis, -forward, 18, 22, "reverse_tool")
