import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cola_side_relocate import displacement_evidence, heel_offset
from recovery import Rejected


class SideRelocateTest(unittest.TestCase):
    def test_only_reviewed_horizontal_heel_offsets_are_available(self):
        axis = np.array([-.98, .15, .03])
        for mm in (18, 30, 42, 54):
            offset = heel_offset(axis, mm)
            self.assertAlmostEqual(np.linalg.norm(offset), mm / 1000.)
            self.assertEqual(offset[2], 0.)
            self.assertLess(float(offset @ axis), 0.)
        with self.assertRaises(Rejected):
            heel_offset(axis, 60)

    def test_checks_signed_motion_not_just_distance(self):
        start = np.eye(4)
        offset = np.array([.017, -.005, 0.])
        end = start.copy()
        end[:3, 3] = offset
        self.assertTrue(displacement_evidence(start, end, offset)["passed"])
        self.assertFalse(displacement_evidence(start, end, -offset)["passed"])

    def test_orientation_and_shortfall_are_independent_gates(self):
        start = np.eye(4)
        end = start.copy()
        offset = np.array([.018, 0., 0.])
        end[:3, 3] = offset
        end[:3, :3] = Rotation.from_euler("z", .21, degrees=True).as_matrix()
        self.assertFalse(displacement_evidence(start, end, offset)["passed"])
        end[:3, :3] = start[:3, :3]
        end[0, 3] -= .00066
        self.assertFalse(displacement_evidence(start, end, offset)["passed"])
