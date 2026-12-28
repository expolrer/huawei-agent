from types import SimpleNamespace
import unittest

import numpy as np

from full_shelf_supported_grasp import tipped_axis_wrist_candidates
from recovery import Rejected
from wine_initial_support29 import axial_witness, physical_palm_contact


class InitialSupportTest(unittest.TestCase):
    def test_partial_turns_reduce_axis_aligned_wrist_depth_without_a_full_flip(self):
        axis = np.array([.26306, -.00755, -.96475])
        exact, candidates = tipped_axis_wrist_candidates(axis)
        self.assertEqual(len(candidates), 12)
        self.assertGreater(exact, 65.)
        for _, pitch, _, _ in candidates:
            angle = np.deg2rad(pitch)
            self.assertLess(abs(axis[0] * np.sin(angle) + axis[2] * np.cos(angle)), abs(axis[2]))
            self.assertLess(abs(pitch), 65.)
        with self.assertRaises(Rejected):
            tipped_axis_wrist_candidates([1., 0., 0.])

    def test_witness_uses_tilted_catalog_axis_and_projected_radius(self):
        transform = np.array([[1., 0., 0., 1.], [0., 0., -1., 2.], [0., 1., 0., 3.], [0., 0., 0., 1.]])
        result = axial_witness([1.05, 1.75, 3.], transform)
        self.assertAlmostEqual(result["axial_height_m"], .25)
        self.assertAlmostEqual(result["radial_distance_m"], .05)

    def test_physics_witness_does_not_count_unloaded_or_wrong_pair(self):
        bottle = SimpleNamespace(name="wine")
        palm = SimpleNamespace(name="gripper_link")
        finger = SimpleNamespace(name="r_gripper_finger_link")
        load = SimpleNamespace(position=np.array([0., 0., .25]), impulse=[.01, 0., 0.], separation=.001)
        none = SimpleNamespace(position=np.zeros(3), impulse=[0., 0., 0.], separation=0.)
        contacts = [SimpleNamespace(bodies=(bottle, palm), points=[load, none]),
                    SimpleNamespace(bodies=(bottle, finger), points=[load])]
        env = SimpleNamespace(scene=SimpleNamespace(get_contacts=lambda: contacts))
        _, witnesses = physical_palm_contact(env, SimpleNamespace(_objs=[bottle]), np.eye(4), np.eye(4))
        self.assertEqual(len(witnesses), 1)
        self.assertAlmostEqual(witnesses[0]["axial_height_m"], .25)
        self.assertAlmostEqual(witnesses[0]["separation_m"], .001)
