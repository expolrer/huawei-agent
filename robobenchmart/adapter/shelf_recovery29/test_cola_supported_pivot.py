import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from cola_supported_pivot import (aisle_route, aisle_yaw_path, check_payload_path, collision_support_points,
                                  local_righting_paths, plan_tilted_aisle, recertify_first_righting, refit_support_plane,
                                  reviewed_contact_prefix, righting_path, screen_measured_righting, verify_deck_faces)
from full_shelf_recipe_close96 import stationary_trim_target
from radial_pose import RadialProfile
from recovery import Rejected


class ColaSupportedPivotTest(unittest.TestCase):
    def setUp(self):
        self.surface = RadialProfile(np.array([0., .04, .18, .23, .27]),
                                     np.array([.03, .038, .038, .027, .018])).support_points(144)
        self.pose = np.eye(4)
        self.pose[:3, :3] = Rotation.from_euler("y", -90., degrees=True).as_matrix()
        self.pose[2, 3] = -(self.surface @ self.pose[2, :3]).min()

    def test_preserves_the_measured_start_and_support_through_the_turn(self):
        path = righting_path(self.pose, self.surface, 0.)
        np.testing.assert_allclose(path[0], self.pose, atol=1e-12)
        np.testing.assert_allclose(path[-1, :3, 2], [0., 0., 1.], atol=1e-11)
        for pose in path:
            skin = self.surface @ pose[:3, :3].T + pose[:3, 3]
            self.assertAlmostEqual(float(skin[:, 2].min()), 0., places=9)

    def test_refuses_a_bottle_outside_the_deck_height_band(self):
        self.pose[2, 3] += .004
        with self.assertRaisesRegex(Rejected, "calibrated deck support"):
            righting_path(self.pose, self.surface, 0.)

    def test_local_righting_has_both_yaw_directions_and_keeps_measured_deck_height(self):
        self.pose[2, 3] += .0004
        branches = list(local_righting_paths(self.pose, self.surface, 0., .27))
        self.assertEqual([yaw for yaw, _ in branches], [0., 2., -2.])
        for _, path in branches:
            self.assertEqual(len(path), 13)
            np.testing.assert_array_equal(path[0], self.pose)
            for pose in path:
                self.assertAlmostEqual(float((self.surface @ pose[2, :3]).min() + pose[2, 3]), .0004)
        self.assertLess(branches[1][1][-1, 1, 2], branches[0][1][-1, 1, 2])
        self.assertGreater(branches[2][1][-1, 1, 2], branches[0][1][-1, 1, 2])

    def test_local_righting_checks_payload_before_arm_and_never_executes(self):
        model = RadialProfile(np.array([0., .04, .18, .23, .27]),
                              np.array([.03, .038, .038, .027, .018]))
        cell = SimpleNamespace(floor=0., x_min=-.5, front=-.5, x_max=.5, back=.5)
        with (patch("cola_supported_pivot.collision_support_points", return_value=self.surface),
              patch("cola_supported_pivot.check_payload_path", return_value=False),
              patch("cola_supported_pivot.roll_arm_path") as arm):
            result = screen_measured_righting(SimpleNamespace(scene=None), self.pose, model, cell)
        self.assertEqual(result["status"], "no_checked_local_righting_path")
        self.assertEqual(result["arm_commands"], 0)
        self.assertEqual(len(result["candidates"]), 3)
        arm.assert_not_called()

    def test_short_contact_prefix_stops_at_the_first_angular_or_travel_violation(self):
        for _, path in local_righting_paths(self.pose, self.surface, 0., .27):
            short = reviewed_contact_prefix(path)
            self.assertGreater(len(short), 1)
            self.assertLess(len(short), len(path))
            rotation = Rotation.from_matrix(short[:, :3, :3] @ path[0, :3, :3].T).magnitude()
            self.assertLessEqual(float(rotation.max()), np.deg2rad(1.25))
            path[1, 1, 3] += .010
            self.assertEqual(len(reviewed_contact_prefix(path)), 1)

    def test_short_contact_pass_does_not_promote_a_rejected_full_sweep(self):
        model = RadialProfile(np.array([0., .04, .18, .23, .27]),
                              np.array([.03, .038, .038, .027, .018]))
        cell = SimpleNamespace(floor=0., x_min=-.5, front=-.5, x_max=.5, back=.5)
        checker = SimpleNamespace(scene=None, start=np.zeros(9), place=lambda *args: None)
        proxies = []

        def check_arm(checker, initial, path, *args, contact_proxy_m, **kwargs):
            proxies.append(contact_proxy_m)
            if not contact_proxy_m:
                return {"status": "roll_arm_geometry_rejected"}
            rotation = Rotation.from_matrix(path[:, :3, :3] @ initial[:3, :3].T).magnitude()
            self.assertLessEqual(float(rotation.max()), np.deg2rad(1.25))
            return {"status": "roll_arm_geometry_checked", "arm_path_rad": np.zeros((3, 7))}

        with (patch("cola_supported_pivot.collision_support_points", return_value=self.surface),
              patch("cola_supported_pivot.check_payload_path", return_value=True),
              patch("cola_supported_pivot.roll_arm_path", side_effect=check_arm),
              patch("cola_supported_pivot.require_arm_frames")):
            result = screen_measured_righting(checker, self.pose, model, cell)
        self.assertEqual(proxies, [0., .00030] * 3)
        self.assertEqual(result["status"], "only_reviewed_short_contact_prefix_checked")
        self.assertEqual(result["arm_commands"], 0)
        self.assertTrue(all(not r["geometry_checked"] and r["reviewed_contact_prefix"]["geometry_checked"]
                            for r in result["candidates"]))

    def test_live_first_righting_rechecks_the_third_translation_before_any_plan(self):
        model = SimpleNamespace(z=[0., .145])
        proof = dict(pose_shelf=self.pose.tolist(), advance_m=[-.002, 0., 0.])
        with (patch("cola_supported_pivot.collision_support_points") as collision,
              self.assertRaisesRegex(Rejected, "did not reproduce")):
            recertify_first_righting(None, self.pose, model, None, np.array([-.0017, 0., 0.]), proof, {})
        collision.assert_not_called()

    def test_support_plane_refit_preserves_start_and_finishes_on_calibrated_deck(self):
        self.pose[2, 3] -= .0017
        path = righting_path(self.pose, self.surface, 0.)
        adjusted, correction = refit_support_plane(path, self.surface, 0.)
        np.testing.assert_array_equal(adjusted[0], path[0])
        np.testing.assert_array_equal(adjusted[:, :2], path[:, :2])
        self.assertAlmostEqual(correction, .0017)
        correction_sequence = adjusted[:, 2, 3] - path[:, 2, 3]
        self.assertTrue(np.all(np.diff(correction_sequence) >= -1e-15))
        self.assertAlmostEqual(float((self.surface @ adjusted[-1, 2, :3] + adjusted[-1, 2, 3]).min()), 0.)

    def test_support_plane_refit_does_not_assume_an_airborne_pose_is_touching(self):
        self.pose[2, 3] += .001
        path = righting_path(self.pose, self.surface, 0.)
        with self.assertRaisesRegex(Rejected, "requires a measured undershoot"):
            refit_support_plane(path, self.surface, 0.)

    def test_one_hypothesis_collision_blocks_the_payload_path(self):
        poses = righting_path(self.pose, self.surface, 0.)[:2]
        report = {}
        with (patch("cola_supported_pivot.check_support_envelope", return_value=.008),
              patch("cola_supported_pivot.slot_geometry", side_effect=[[], [], [], Rejected("stock contact")])):
            passed = check_payload_path(object(), self.pose, poses, self.surface, None, report)
        self.assertFalse(passed)
        self.assertEqual(report["blocked_pose"], 1)
        self.assertEqual(report["payload_hypotheses_checked"], 3)
        self.assertEqual(report["reason"], "stock contact")

    def test_plane_uncertainty_does_not_rotate_depth_error_into_the_deck(self):
        pose = righting_path(self.pose, self.surface, 0.)[-1]
        seen = []
        with (patch("cola_supported_pivot.check_support_envelope", return_value=.008),
              patch("cola_supported_pivot.slot_geometry", side_effect=lambda _, p: seen.append(p.copy()) or [])):
            report = {}
            self.assertTrue(check_payload_path(object(), self.pose, [pose], self.surface, None, report,
                                               deck_faces_only=True, deck_plane_uncertainty=True))
        self.assertEqual(len(seen), 5)
        np.testing.assert_allclose(np.asarray(seen)[:, 2, 3], pose[2, 3])
        np.testing.assert_allclose(np.asarray(seen)[:, :2, 3] - pose[:2, 3],
                                   [[0., 0.], [-.001, 0.], [.001, 0.], [0., -.001], [0., .001]])

    def test_collision_support_uses_shape_local_offsets(self):
        mesh = SimpleNamespace(get_vertices=lambda: [[0., 0., 0.], [.04, 0., 0.], [0., 0., .27]])
        shape = SimpleNamespace(get_collision_geometry=lambda: mesh)
        offset = np.eye(4)
        offset[:3, :3] = Rotation.from_euler("z", 90., degrees=True).as_matrix()
        offset[:3, 3] = [0., .001, .002]
        scene = SimpleNamespace(shapes=[shape], offsets=[SimpleNamespace(to_transformation_matrix=lambda: offset)])
        np.testing.assert_allclose(collision_support_points(scene), [[0., .001, .002],
                                                                    [0., .041, .002],
                                                                    [0., .001, .272]], atol=1e-12)

    def test_aisle_staging_turns_shoulder_without_lifting_or_moving_its_pivot(self):
        path = aisle_yaw_path(self.pose, .27)
        np.testing.assert_allclose(path[0], self.pose)
        pivots = path[:, :3, 3] + .4 * .27 * path[:, :3, 2]
        np.testing.assert_allclose(pivots, np.repeat(pivots[:1], len(path), axis=0), atol=1e-12)
        self.assertLess((path[-1, :3, 3] + .9 * .27 * path[-1, :3, 2])[1], -.07)
        np.testing.assert_allclose(path[:, 2, :], np.repeat(self.pose[None, 2, :], len(path), axis=0), atol=1e-12)

    def test_plane_route_must_clear_obstacle_between_grid_nodes(self):
        statistics = {}

        def clear(node):
            return "side wall" if node[0] < 12 and node[1] == 16 else None

        path = aisle_route(clear, statistics)
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1][1], 70)
        self.assertTrue(any(x == 12 and angle == 16 for x, angle in path))
        self.assertTrue(all(clear(node) is None for node in path))
        self.assertGreater(statistics["states_blocked"], 0)

    def test_plane_route_refuses_an_unavoidable_obstacle(self):
        self.assertIsNone(aisle_route(lambda node: "wall" if node[1] == 16 else None, {}))

    def test_depth_route_can_clear_a_rear_item_without_changing_shelf_height(self):
        def clear(node):
            return "rear item" if node[2] < 8 and 16 <= node[1] <= 22 else None

        info = {}
        path = aisle_route(clear, info, max_outward_mm=16, goal_test=lambda n: n[1] >= 25)
        self.assertIsNotNone(path)
        self.assertEqual(path[0], (0, 0, 0))
        self.assertTrue(all(clear(node) is None for node in path))
        self.assertTrue(any(depth == 8 for _, _, depth in path))
        self.assertFalse(info["reached_search_budget"])

    def test_shallow_side_contact_is_not_support(self):
        floor = .58
        support = dict(depth_m=.001, normal_shelf=[0., 0., 1.], point_shelf_m=[0., 0., .579])
        verify_deck_faces([support], floor)
        with self.assertRaisesRegex(Rejected, "outside the permitted"):
            verify_deck_faces([dict(support, normal_shelf=[0., 1., 0.])], floor)
        with self.assertRaisesRegex(Rejected, "outside the permitted"):
            verify_deck_faces([dict(support, point_shelf_m=[0., 0., .61])], floor)

    def test_tilt_branch_keeps_support_and_checked_pitch_prefix(self):
        info = {}
        limits = (0., np.array([-.4, -.1]), np.array([.4, .2]))
        with (patch("cola_supported_pivot.check_payload_path", return_value=True),
              patch("cola_supported_pivot.aisle_route", side_effect=[None, [(0, 0, 0), (4, 40, 8)]])):
            path = plan_tilted_aisle(object(), self.pose, self.surface, .27, limits, info)
        self.assertEqual(len(info["tilt_branches"]), 2)
        self.assertAlmostEqual(info["selected_aisle_pitch_deg"], 6., places=8)
        self.assertAlmostEqual(info["planned_aisle_yaw_deg"], 20., places=8)
        np.testing.assert_allclose(path[0], self.pose, atol=1e-12)
        for pose in path:
            z = self.surface @ pose[2, :3] + pose[2, 3]
            self.assertAlmostEqual(float(z.min()), 0., places=9)

    def test_cola_trim_uses_its_verified_aperture_without_widening_other_grasp_windows(self):
        reads = {side: dict(passes_grasp_check=True, force_n=.72) for side in ("left", "right")}
        grip = (.0379 - .02) / .03
        self.assertAlmostEqual(stationary_trim_target(grip, reads, cola_grasp=True), .03775)
        with self.assertRaises(Rejected):
            stationary_trim_target(grip, reads)
        reads["left"]["force_n"] = 1.11
        with self.assertRaises(Rejected):
            stationary_trim_target(grip, reads, cola_grasp=True)


if __name__ == "__main__":
    unittest.main()
