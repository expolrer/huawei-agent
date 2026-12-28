import unittest

import numpy as np

from depth_grasp_retime import bowed_waypoints, coarse_first_indices, ease_waypoints, envelope, resample_reference


class JointRetimingTest(unittest.TestCase):
    def test_curve_keeps_grasp_and_entry_endpoints(self):
        q = bowed_waypoints([0., 0., 0.], [.15, 0., 0.], [0., -.01, .012])
        np.testing.assert_allclose(q[[0, -1]], [[0., 0., 0.], [.15, 0., 0.]])
        np.testing.assert_allclose(q[4], [.075, -.01, .012])
        self.assertTrue(np.all(np.diff(q[:, 0]) > 0.))

    def test_clearance_order_keeps_every_probe(self):
        indices = list(coarse_first_indices(170))
        self.assertEqual(indices[:3], [85, 42, 128])
        self.assertEqual(sorted(indices), list(range(170)))

    def test_easing_preserves_corners_and_discrete_rest_boundaries(self):
        start = np.zeros(7)
        path = np.array([[.24, 0., 0., 0., 0., 0., 0.], [.24, -.22, 0., 0., 0., 0., 0.]])
        plan = ease_waypoints(path, start, 20, .65, 1.75, 100)
        np.testing.assert_allclose(plan[-1], path[-1])
        np.testing.assert_allclose(plan[np.where(plan[:, 1] < 0.)[0][0] - 1], path[0])
        v, a = envelope(plan, start, 20)
        self.assertLessEqual(v, .65)
        self.assertLessEqual(a, 1.75)

    def test_stretch_respects_stop_and_budget(self):
        start = np.zeros(7)
        path = np.zeros((4, 7))
        path[:, 0] = [.0125, .025, .0375, .05]
        plan = resample_reference(path, start, 20, .9, 2.5, 15)
        self.assertGreater(len(plan), len(path))
        self.assertLessEqual(envelope(plan, start, 20)[1], 2.5)
        with self.assertRaises(ValueError):
            resample_reference(path, start, 20, .9, 2.5, 4)
        with self.assertRaises(ValueError):
            ease_waypoints(path, start, 20, .65, 1.75, 3)
