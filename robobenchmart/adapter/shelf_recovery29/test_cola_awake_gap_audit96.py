import unittest

import numpy as np

from cola_awake_gap_audit96 import support_gap


class ProjectionGapTest(unittest.TestCase):
    def test_a_clear_depth_axis_proves_separation_in_either_pair_order(self):
        a = np.array([[0., 0., 0.], [0., 1., 0.], [1., .8, 1.]])
        b = a + [0., 1.003, 0.]
        for first, second in ((a, b), (b, a)):
            gap, axis = support_gap(first, second, np.eye(3))
            self.assertAlmostEqual(gap, .003)
            self.assertEqual(axis, [0., 1., 0.])


if __name__ == "__main__":
    unittest.main()
