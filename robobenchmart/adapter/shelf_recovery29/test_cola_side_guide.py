import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cola_side_guide import check_unload_step, guide_shifts, subdivisions, time_guide_segment, yaw_lever
from recovery import Rejected


class ColaSideGuideTest(unittest.TestCase):
    def test_contact_far_from_center_increases_signed_yaw_lever(self):
        for heading in (-90, 90):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler("y", heading, degrees=True).as_matrix()
            h = .25
            neck = .72 * h * pose[:3, 2]
            base = .28 * h * pose[:3, 2]
            self.assertAlmostEqual(yaw_lever(neck, [0., -1., 0.], pose, h, .5), .055)
            self.assertAlmostEqual(yaw_lever(base, [0., 1., 0.], pose, h, .5), .055)
            self.assertLess(yaw_lever(base, [0., -1., 0.], pose, h, .5), 0.)
            self.assertGreater(yaw_lever(neck, [0., -1., 0.], pose, h, .1), .15)

    def test_neck_and_heel_search_run_in_opposite_axial_directions_without_lift(self):
        axis = np.array([-.98, .15, .03])
        neck, heel = [guide_shifts(axis, mode) for mode in ("side-neck", "side-heel")]
        for (distance, n), (_, p) in zip(neck, heel):
            np.testing.assert_allclose(n, -p)
            self.assertEqual(n[2], 0.)
            self.assertGreater(n @ axis, 0.)
            self.assertAlmostEqual(np.linalg.norm(n), distance)

    def test_coupled_jaws_only_open_in_bounded_samples(self):
        start = np.array([.1, .025, .025])
        end = np.array([.1, .02703, .02703])
        steps = subdivisions(start, end, .0001)
        self.assertLessEqual(np.max(abs(np.diff(np.vstack((start, steps)), axis=0))), .0001)
        np.testing.assert_array_equal(steps[-1], end)
        np.testing.assert_array_equal(steps[:, 1], steps[:, 2])
        np.testing.assert_array_equal(steps[:, 0], start[0])

    def test_off_pad_contacts_may_only_leave_the_original_stationary_grasp(self):
        left, right = ("left", "proximal"), ("right", "distal")
        check_unload_step({left: .0004, right: .0001}, {left: .0003})
        with self.assertRaises(Rejected):
            check_unload_step({left: .0004}, {left: .0003, right: .0001})
        with self.assertRaises(Rejected):
            check_unload_step({left: .0004}, {left: .00041})

    def test_quintic_retime_respects_bounds_and_keeps_fixed_joints(self):
        a = np.array([.10, .0, .02, .02])
        b = a + [.015, .0, .003, .003]
        dt = .01
        path = time_guide_segment(a, b, [0], [2, 3], dt)
        padded = np.vstack((a, a, path, b))
        self.assertLessEqual(np.max(abs(np.diff(padded[:, 0]))) / dt, .09)
        self.assertLessEqual(np.max(abs(np.diff(padded[:, 0], n=2))) / dt**2, .25)
        self.assertLessEqual(np.max(abs(np.diff(padded[:, 2]))) / dt, .002)
        np.testing.assert_array_equal(path[-1], b)
        np.testing.assert_array_equal(path[:, 1], 0.)
