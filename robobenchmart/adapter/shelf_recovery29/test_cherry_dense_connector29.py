import unittest

import numpy as np

from cherry_dense_connector29 import EDGE_STEP_RAD, JointEdgeValidator, bidirectional_joint_path, edge_samples
from recovery import Rejected


class DenseJointConnectorTests(unittest.TestCase):
    def test_edge_checks_endpoint_and_interior_with_linf_spacing_bound(self):
        start, goal = np.array([0., .3]), np.array([.13, -.02])
        path = edge_samples(start, goal)
        np.testing.assert_array_equal(path[-1], goal)
        self.assertLessEqual(np.max(abs(np.diff(np.vstack((start, path)), axis=0))), EDGE_STEP_RAD)
        valid = JointEdgeValidator(lambda q: not .058 <= q[0] <= .068, max_queries=1000, seconds=5.)
        self.assertFalse(valid(start, goal))
        self.assertEqual(valid.blocked_edges, 1)

    def test_bidirectional_path_bends_around_a_thin_obstacle(self):
        def clear(q):
            return not (.491 <= q[0] <= .509 and abs(q[1]) < .28)

        start, goal = np.array([0., 0.]), np.array([1., 0.])
        valid = JointEdgeValidator(clear, max_queries=10000, seconds=8.)
        path = bidirectional_joint_path(start, goal, [[-1., 1.5], [-1., 1.]], valid, seed=29)
        np.testing.assert_array_equal(path[[0, -1]], [start, goal])
        self.assertGreater(len(path), 2)
        self.assertGreater(valid.blocked_edges, 0)
        for a, b in zip(path[:-1], path[1:]):
            self.assertTrue(all(clear(q) for q in edge_samples(a, b, .001)))

    def test_search_rejects_colliding_endpoint_and_honors_state_budget(self):
        start, goal = np.array([0., 0.]), np.array([1., 0.])
        valid = JointEdgeValidator(lambda q: q[0] < .9, max_queries=100, seconds=5.)
        with self.assertRaisesRegex(Rejected, "colliding start or stand-off"):
            bidirectional_joint_path(start, goal, [[-1., 2.], [-1., 1.]], valid, seed=29)
        valid = JointEdgeValidator(lambda q: True, max_queries=1, seconds=5.)
        with self.assertRaisesRegex(Rejected, "bounded collision search"):
            bidirectional_joint_path(start, goal, [[-1., 2.], [-1., 1.]], valid, seed=29)
