import json
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from cola_contact_torque import (cone_torque_lever, finger_gap_along_y, gravity_against_righting, radial_contact_load,
                                 radial_roll_pose, scan_contact_moment_bands, scan_staggered_bands,
                                 supported_response, torque_proposals)


class ContactTorqueTest(unittest.TestCase):
    def test_gap_uses_inner_surfaces_and_is_invariant_to_finger_order(self):
        left, right = [-.05, -.019], [.021, .048]
        self.assertAlmostEqual(finger_gap_along_y(left, right), .040)
        self.assertAlmostEqual(finger_gap_along_y(right, left), .040)

    def test_axial_roll_holds_support_height_and_brackets_horizontal_motion(self):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        pose[2, 3] = .05
        surface = np.array([[.05, 0., 0.], [-.05, 0., 0.], [0., .04, .2], [0., -.04, .2]])
        no_slip = radial_roll_pose(pose, surface, np.pi / 4., 1.)
        stationary = radial_roll_pose(pose, surface, np.pi / 4., 0.)
        np.testing.assert_allclose(no_slip[:, 2], pose[:, 2])
        np.testing.assert_allclose(stationary[:2, 3], pose[:2, 3])
        self.assertLess(no_slip[1, 3], stationary[1, 3])
        self.assertAlmostEqual((surface @ no_slip[2, :3] + no_slip[2, 3]).min(), 0.)

    def test_staggered_bands_have_opposed_normals_and_finite_jaw_travel(self):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        pose[2, 3] = .06
        model = SimpleNamespace(z=np.array([0., .25]), radius=np.array([.04, .03]))
        scan = scan_staggered_bands(pose, model, np.zeros(3), np.array([0., -1., 0.]), .2, 1.5)
        self.assertGreater(scan["pair_count"], 0)
        self.assertTrue(all(.025 <= p["aperture_m"] <= .088 for p in scan["best_candidates"]))
        self.assertTrue(all(.009 <= abs(np.diff(p["axial_height_m"])[0]) <= .021 for p in scan["best_candidates"]))
        json.dumps(scan, allow_nan=False)
        filtered = scan_staggered_bands(pose, model, np.zeros(3), np.array([0., -1., 0.]), .2, 1.5,
                                        minimum_gap=.060)
        self.assertTrue(all(row["best_candidate"]["aperture_m"] >= .060
                            for row in filtered["force_frontier_by_friction"]))
        json.dumps(filtered, allow_nan=False)

    def test_opposition_screen_emits_plain_json_and_is_bounded_by_unrestricted_contact(self):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        pose[2, 3] = .06
        model = SimpleNamespace(z=np.array([0., .25]), radius=np.array([.035, .035]))
        counts = scan_contact_moment_bands(pose, model, np.zeros(3), np.array([0., -1., 0.]), np.float64(.2), 1.5)
        self.assertGreater(counts["pair_count"], 0)
        self.assertLessEqual(max(counts["viable_pairs"]), counts["ideal_force_pairs"])
        json.dumps(counts, allow_nan=False)

    def test_static_friction_cone_preserves_force_and_wont_pull_into_the_pad(self):
        n = np.array([1., 0., 0.])
        self.assertAlmostEqual(cone_torque_lever(np.array([0., 1., 0.]), n, 1.), 2. ** -.5)
        self.assertAlmostEqual(cone_torque_lever(-n, n, 1.), 0.)
        self.assertAlmostEqual(cone_torque_lever(n, n, 1.), 1.)

    def test_gravity_resistance_changes_when_support_is_beyond_the_center_of_mass(self):
        gravity = np.array([0., 0., -7.])
        supports = np.array([[0., 0., 0.], [0.2, 0., 0.]])
        result = gravity_against_righting(np.array([.1, 0., .05]), gravity, supports, np.array([0., -1., 0.]))
        np.testing.assert_allclose(result, [.7, 0.])

    def test_cylindrical_side_normal_points_toward_axis(self):
        model = SimpleNamespace(z=[0., .25], radius=[.035, .035])
        np.testing.assert_allclose(radial_contact_load(np.array([.03, 0., .1]), np.eye(4), model), [-1., 0., 0.])

    def test_small_rotation_raises_the_bottle_axis_without_removing_deck_support(self):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        pose[2, 3] = .05
        surface = np.array([[.05, 0., 0.], [.05, 0., .2], [-.05, 0., 0.], [-.05, 0., .2]])
        rotated = supported_response(pose, surface, np.deg2rad(.20))
        self.assertGreater(rotated[2, 2], pose[2, 2])
        self.assertAlmostEqual((surface @ rotated[2, :3] + rotated[2, 3]).min(), 0.)

    def test_load_pressure_follows_the_positive_lever_not_the_opposite_pad(self):
        witness = dict(left=dict(min_righting_lever_m=-.04, inward_shelf=[1., 0., 0.]),
                       right=dict(min_righting_lever_m=.04, inward_shelf=[-1., 0., 0.]))
        cases = list(torque_proposals("load", np.eye(4), np.eye(4), witness))
        self.assertEqual(len(cases), 3)
        np.testing.assert_allclose(cases[0]["translation_m"], [-.0001, 0., 0.])
