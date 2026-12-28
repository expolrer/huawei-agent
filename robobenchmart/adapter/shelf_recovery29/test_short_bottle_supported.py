import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from recovery import Rejected
from shelf_arm_frames import ShelfCell
from short_bottle_placement import clipped_support_margin
from short_bottle_supported import join_standing_endpoint, verified_flat_deck_witness


class FlatDeckWitnessTest(unittest.TestCase):
    def test_endpoint_join_keeps_start_and_orientation_and_reaches_verified_xy(self):
        base = np.repeat(np.eye(4)[None], 451, axis=0)
        base[:, :3, :3] = Rotation.from_euler("y", np.linspace(90., 0., len(base)), degrees=True).as_matrix()
        target = np.eye(4)
        target[:2, 3] = [.007, -.003]
        path = join_standing_endpoint(base, target, .002, .5, 8.)
        np.testing.assert_array_equal(path[0], base[0])
        np.testing.assert_array_equal(path[:, :3, :3], base[:, :3, :3])
        np.testing.assert_allclose(path[-1], target, atol=1e-10)
        self.assertLess(np.max(np.linalg.norm(np.diff(path[:, :2, 3], axis=0), axis=1)), .001)
        inset = join_standing_endpoint(base, target, .002, .5, 8., inset_m=.002)
        np.testing.assert_allclose(inset[[0, -1]], path[[0, -1]], atol=1e-10)
        np.testing.assert_allclose((inset - path)[425, :3, 3], [0., .002, 0.], atol=1e-10)
        target[:3, :3] = Rotation.from_euler("z", 45., degrees=True).as_matrix()
        with self.assertRaisesRegex(Rejected, "differs"):
            join_standing_endpoint(base, target, .002, .5, 8.)

    def test_clipped_footprint_requires_real_area_and_centroid_clearance(self):
        mesh = SimpleNamespace(vertices=np.array([[-.02, -.02, 0.], [.02, -.02, 0.], [.02, .02, 0.], [-.02, .02, 0.]]),
                               edges_unique=np.array([[0, 1], [1, 2], [2, 3], [3, 0]]))
        cell = ShelfCell(-.2, .2, 0., .2, 0., None)
        pose = np.eye(4)
        pose[1, 3] = .0195
        masses = np.array([[0., 0., .05]])
        measured = clipped_support_margin(mesh, pose, cell, masses)
        self.assertAlmostEqual(measured["support_fraction"], .9875)
        self.assertAlmostEqual(measured["min_center_margin_m"], .0195)
        pose[1, 3] = .019
        with self.assertRaisesRegex(Rejected, "98% area"):
            clipped_support_margin(mesh, pose, cell, masses)

    def test_flat_plane_allows_only_shallow_interior_contact(self):
        import trimesh

        mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])
        cell = ShelfCell(0., 1., 0., 1., 0., None)
        witness, proven = verified_flat_deck_witness(mesh, cell)
        hit = dict(point_shelf_m=[.1, .1, 0.], obstacle="mixed_shelf_0_105",
                   depth_m=.00011, normal_shelf=[1., 0., 0.])
        self.assertTrue(witness(hit))
        self.assertEqual(len(proven), 1)
        self.assertFalse(witness(dict(hit, depth_m=.001)))
        self.assertFalse(witness(dict(hit, point_shelf_m=[.0001, .1, 0.])))
        self.assertFalse(witness(dict(hit, obstacle="neighbor")))

    def test_nearby_vertical_face_rejects_even_at_deck_height(self):
        import trimesh

        mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0],
                                         [.1, .09, -.005], [.1, .11, .005], [.1, .11, -.005]],
                               faces=[[0, 1, 2], [3, 4, 5]])
        cell = ShelfCell(0., 1., 0., 1., 0., None)
        witness, _ = verified_flat_deck_witness(mesh, cell)
        self.assertFalse(witness(dict(point_shelf_m=[.1, .1, 0.], obstacle="mixed_shelf_0_105",
                                      depth_m=.00011, normal_shelf=[1., 0., 0.])))
