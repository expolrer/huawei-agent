import unittest

import numpy as np

from cola_wide_grasp import paired_witness_error, plan_preshape, trying_poses
from recovery import Rejected


class WideGraspTest(unittest.TestCase):
    def test_preshape_adds_clearance_using_the_calibrated_two_jaw_aperture(self):
        self.assertAlmostEqual(plan_preshape(.0456, .0394, .0794, .048), .0281)
        self.assertEqual(plan_preshape(.088, .0394, .0794, .048), .048)
        with self.assertRaises(Rejected):
            plan_preshape(.0456, .0394, .0500, .048)

    def test_orientation_axis_goes_through_staggered_pad_locations(self):
        p = np.array([[0., -.02, .01], [.020, .02, 0.]])
        cases = list(trying_poses(p, (-25., 0., 25.)))
        self.assertGreater(len(cases), 2)
        for polarity, _, middle, axes in cases:
            np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-12)
            np.testing.assert_allclose(middle, p.mean(axis=0))
            self.assertAlmostEqual(np.linalg.det(axes), 1.)
            self.assertGreater(polarity * float((p[1] - p[0]) @ axes[:, 1]), .039)

    def test_endpoint_witnesses_allow_either_left_right_assignment(self):
        p = [[.01, -.02, 0.], [-.01, .02, 0.]]
        self.assertAlmostEqual(paired_witness_error(p, p[::-1]), 0.)
        self.assertGreater(paired_witness_error(p, [[0., 0., 0.], [.01, .02, .01]]), .005)
