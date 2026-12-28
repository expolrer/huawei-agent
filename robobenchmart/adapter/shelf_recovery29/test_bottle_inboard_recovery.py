import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from bottle_inboard_recovery import recovery_admission, shoulder_impulse


class InboardRecoveryTest(unittest.TestCase):
    def test_impulse_through_section_does_not_add_yaw_moment(self):
        bounds = np.array([[-.04, -.04, -.004], [.04, .04, .304]])
        point, speed = shoulder_impulse(bounds, (.48, .88), 1.19)
        self.assertAlmostEqual(np.linalg.norm(point[:2]), .036)
        self.assertAlmostEqual(float(np.cross(point, speed)[2]), 0.)
        self.assertGreater(speed[1], 0.)
        self.assertEqual(speed[2], 0.)

    def test_requires_tilt_and_base_in_the_original_lane(self):
        cell = SimpleNamespace(x_min=-.1, x_max=.1, front=-.2, back=.2, floor=.6)
        pose = np.eye(4)
        pose[2, 3] = .6
        self.assertFalse(recovery_admission(pose, cell)[0])
        pose[:3, :3] = Rotation.from_euler("x", 12., degrees=True).as_matrix()
        self.assertTrue(recovery_admission(pose, cell)[0])
        pose[1, 3] = -.205
        self.assertFalse(recovery_admission(pose, cell)[0])
