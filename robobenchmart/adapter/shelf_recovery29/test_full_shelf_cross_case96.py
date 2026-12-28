from types import SimpleNamespace
import unittest

import numpy as np

from full_shelf_cross_case96 import lateral_disturbance, side_pivot_disturbance
from full_shelf_supported_transfer import closure_axis_pad_stances, optical_insertion_stances


class ClosureAxisTiltTest(unittest.TestCase):
    def test_optical_advance_changes_only_insertion_distance(self):
        basis = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        initial = np.array([.1, .2, .3])
        stance = dict(basis=basis, grasp_xyz=initial)
        rows = list(optical_insertion_stances([stance]))
        self.assertEqual(len(rows), 3)
        for row in rows:
            np.testing.assert_array_equal(row["basis"], basis)
            np.testing.assert_allclose(row["grasp_xyz"], initial + [0., row["optical_insertion_m"], 0.])
        with self.assertRaises(ValueError):
            list(optical_insertion_stances([stance], advances_m=(.007,)))

    def test_tilt_keeps_jaw_axis_and_cross_section_depth(self):
        center = np.array([.2, .3, .4])
        stance = dict(basis=np.eye(3), grasp_xyz=center - [.025, 0., 0.], offset_m=-.006)
        rows = list(closure_axis_pad_stances([stance], lambda _: center))
        self.assertEqual([r["closure_axis_tilt_deg"] for r in rows], [-8., -4., 4., 8.])
        for row in rows:
            basis = np.array(row["basis"])
            np.testing.assert_allclose(basis[:, 1], [0., 1., 0.], atol=1e-12)
            np.testing.assert_allclose(center - row["grasp_xyz"], .025 * basis[:, 0], atol=1e-12)
        with self.assertRaises(ValueError):
            list(closure_axis_pad_stances([stance], lambda _: center, tilts_deg=(9.,)))


class LateralDisturbanceTest(unittest.TestCase):
    def test_bottom_edge_pivot_velocity_leaves_the_pivot_stationary(self):
        actor = SimpleNamespace()
        box = np.array([[-.038, -.038, -.004], [.038, .038, .179]])
        ev = side_pivot_disturbance(actor, np.eye(4), box, 1)
        self.assertAlmostEqual(ev["pivot_radius_m"], .034)
        np.testing.assert_allclose(actor.linear_velocity + np.cross(actor.angular_velocity, [.034, 0., -.0875]),
                                   np.zeros(3), atol=1e-7)
        self.assertIsNone(side_pivot_disturbance(actor, np.eye(4), box, 2))

    def test_diagonal_pivot_rotates_the_same_bottom_edge_seed_into_the_shelf(self):
        actor = SimpleNamespace()
        box = np.array([[-.038, -.038, -.004], [.038, .038, .179]])
        ev = side_pivot_disturbance(actor, np.eye(4), box, 1, heading_deg=35.)
        phi = np.deg2rad(35.)
        center_to_pivot = [.034 * np.cos(phi), .034 * np.sin(phi), -.0875]
        self.assertGreater(ev["shelf_velocity_m_s"][1], 0.)
        np.testing.assert_allclose(actor.linear_velocity + np.cross(actor.angular_velocity, center_to_pivot),
                                   np.zeros(3), atol=1e-7)

    def test_lateral_impulse_is_shelf_relative_and_only_applied_once(self):
        actor = SimpleNamespace()
        frame = np.eye(4)
        frame[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]

        event = lateral_disturbance(actor, frame, None, 1, speed=.045, roll=4.3)
        self.assertAlmostEqual(event["shelf_x_velocity_m_s"], .045)
        np.testing.assert_allclose(actor.linear_velocity, [0., .045, 0.])
        np.testing.assert_allclose(actor.angular_velocity, [-4.3, 0., 0.])
        actor.linear_velocity = np.zeros(3)
        self.assertIsNone(lateral_disturbance(actor, frame, None, 2, speed=.045, roll=4.3))
        np.testing.assert_array_equal(actor.linear_velocity, np.zeros(3))
