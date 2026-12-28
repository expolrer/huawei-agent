import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cola_planar_reposition import angle_to_aisle_sign, measured_neck_turn, measured_planar_turn, planar_pose


class ColaPlanarTest(unittest.TestCase):
    def test_signed_turn_swings_the_neck_toward_the_aisle_at_either_heading(self):
        for heading in (-90., 90.):
            p = np.eye(4)
            p[:3, :3] = Rotation.from_euler("y", heading, degrees=True).as_matrix()
            p[:3, 3] = [.1, .2, .05]
            s = angle_to_aisle_sign(p)
            q = planar_pose(p, .25, s * 14., .3)
            self.assertLess((q[:3, 3] + .25 * q[:3, 2])[1], (p[:3, 3] + .25 * p[:3, 2])[1])
            np.testing.assert_allclose(q[:3, 3] + .3 * .25 * q[:3, 2], p[:3, 3] + .3 * .25 * p[:3, 2])
            self.assertAlmostEqual(q[2, 3], p[2, 3])
            self.assertAlmostEqual(measured_neck_turn(p, q), s * 14.)
            self.assertAlmostEqual(measured_planar_turn(p, q), s * 14.)
