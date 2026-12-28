import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cola_axial_continuation96 import retarget_grasp
from cola_distinct_approach import measured_command_pace, reverse_cartesian_samples, route_separation


def cartesian_tip(q):
    m = np.eye(4)
    m[:3, 3] = q[:3]
    return m


class DistinctApproachTest(unittest.TestCase):
    def test_midpoint_entering_stop_window_rejects_the_route(self):
        start = np.array([-.1, 0., 0., 0., 0., 0., 0.])
        end = -start
        witness = np.zeros((1, 7))
        report = route_separation(cartesian_tip, start, np.array([end]), witness)
        self.assertFalse(report["admitted"])
        self.assertEqual(report["minimum_tcp_distance_m"], 0.)

    def test_far_corridor_is_distinct_in_both_spaces(self):
        start = np.array([-.1, 0., .08, 0., 0., 0., 0.])
        end = start.copy()
        end[0] *= -1
        self.assertTrue(route_separation(cartesian_tip, start, np.array([end]), np.zeros((1, 7)))["admitted"])

    def test_corridors_leave_the_grasp_on_opposite_sides(self):
        for sign in (-1., 1.):
            samples = list(reverse_cartesian_samples(np.eye(4), np.eye(3), sign))
            np.testing.assert_allclose(samples[-1][:3, 3], [.018, -.12, sign * .048])
            self.assertEqual(np.sign(samples[0][2, 3]), sign)

    def test_guard_pitch_changes_aisle_orientation_not_grasp_position(self):
        typical = list(reverse_cartesian_samples(np.eye(4), np.eye(3), -1.))
        guard = list(reverse_cartesian_samples(np.eye(4), np.eye(3), -1., lower_guard_pitch=-1))
        np.testing.assert_array_equal(typical[0], guard[0])
        np.testing.assert_array_equal(typical[-1][:3, 3], guard[-1][:3, 3])
        self.assertGreater(typical[-1][2, 1], 0.)
        self.assertLess(guard[-1][2, 1], 0.)
        neutral = list(reverse_cartesian_samples(np.eye(4), np.eye(3), -1., lower_guard_pitch=0))
        np.testing.assert_array_equal(neutral[-1][:3, :3], np.eye(3))

    def test_dogleg_gets_into_aisle_before_lowering(self):
        samples = list(reverse_cartesian_samples(np.eye(4), np.eye(3), -1., style="dogleg"))
        prep = next(p for p in samples if p[2, 3] < 0.)
        self.assertLessEqual(prep[1, 3], -.030)
        np.testing.assert_allclose(samples[-1][:3, 3], [.035, -.136, -.044])

    def test_optical_tail_keeps_the_initial_segment_on_the_grasp_axis(self):
        pose = np.eye(4)
        pose[:3, 3] = [1., 2., 3.]
        samples = list(reverse_cartesian_samples(pose, np.eye(3), -1., style="optical_tail"))
        for sample in samples[:6]:
            np.testing.assert_array_equal(sample[:2, 3], pose[:2, 3])
            np.testing.assert_array_equal(sample[:3, :3], np.eye(3))
        self.assertAlmostEqual(samples[5][2, 3], 3. - .035)

    def test_command_pace_checks_slowed_steps_and_rest_transitions(self):
        start = np.zeros(7)
        good = measured_command_pace(start, np.full((1, 7), .003), .05)
        bad = measured_command_pace(start, np.full((1, 7), .048), .05)
        self.assertTrue(good["admitted"])
        self.assertFalse(bad["admitted"])
        self.assertEqual(good["command_count"], 3)

    def test_pose_retarget_retains_tool_frame_relative_to_package(self):
        shelf = np.eye(4)
        shelf[:3, 3] = [1., .5, 0.]
        old = np.eye(4)
        before = np.eye(4)
        before[:3, 3] = [1.02, .51, -.02]
        new = np.eye(4)
        new[:3, 3] = [.001, 0., .002]
        new[:3, :3] = Rotation.from_euler("x", 3., degrees=True).as_matrix()
        target = retarget_grasp(shelf, old, new, before)
        np.testing.assert_allclose(np.linalg.solve(shelf @ new, target), np.linalg.solve(shelf @ old, before), atol=1e-12)
