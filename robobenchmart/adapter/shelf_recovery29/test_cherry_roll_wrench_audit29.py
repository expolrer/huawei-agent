import unittest

import numpy as np

from cherry_roll_wrench_audit29 import impulse_wrench


class CherryRollWrenchTest(unittest.TestCase):
    def test_couple_has_no_net_force_and_preserves_moment(self):
        points = [([.02, 0., 0.], [0., .01, 0.]), ([-.02, 0., 0.], [0., -.01, 0.])]
        for pivot in (np.zeros(3), [.01, .03, -.01]):
            force, moment = impulse_wrench(points, pivot, .01)
            np.testing.assert_allclose(force, np.zeros(3), atol=1e-12)
            np.testing.assert_allclose(moment, [0., 0., .04], atol=1e-12)

    def test_single_force_moment_changes_with_reference_point(self):
        force, moment = impulse_wrench([([.02, 0., 0.], [0., 0., .03])], [.01, 0., 0.], .01)
        np.testing.assert_allclose(force, [0., 0., 3.])
        np.testing.assert_allclose(moment, [0., -.03, 0.])

    def test_empty_manifold(self):
        np.testing.assert_allclose(impulse_wrench([], np.zeros(3), .01), np.zeros((2, 3)))
