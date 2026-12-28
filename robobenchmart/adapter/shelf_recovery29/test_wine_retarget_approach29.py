import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from full_shelf_supported_grasp import PalmSweepRejected, approach_pace_ok, endpoint_relief_candidates
from recovery import Rejected
from wine_retarget_approach29 import (braking_path, checked_tail_relief, lower_support_direction,
                                    palm_anchor_lateral_offset, remapped_palm, reseed_approach,
                                    restoring_relief_direction, rigid_axis_update, slow_observed_contact_window,
                                    staged_relief_weights)


class WineRetargetApproachTest(unittest.TestCase):
    def test_anchor_lateral_relief_uses_contact_travel_preserving_depth(self):
        palm = np.eye(4)
        anchor = np.array([0., 0., .04])
        shelf_x = np.array([1., 0., 0.])
        palm[:3, 3] = [.00004, .0005, -.0008]
        np.testing.assert_allclose(palm_anchor_lateral_offset(palm, anchor, anchor, shelf_x, .5),
                                   [-.00002, 0., 0.])
        palm[:3, :3] = Rotation.from_euler("y", -1., degrees=True).as_matrix()
        np.testing.assert_allclose(palm_anchor_lateral_offset(palm, anchor, anchor, shelf_x, 1.),
                                   [.00008, 0., 0.])
        np.testing.assert_allclose(palm_anchor_lateral_offset(palm, anchor, anchor, shelf_x, 0.), np.zeros(3))

    def test_lower_support_keeps_outward_component_without_lateral_shift(self):
        axis = np.array([0., 0., 1.])
        outward = np.array([0., -1., 0.])
        np.testing.assert_allclose(lower_support_direction(outward, axis, axis), [0., -1., -1.])
        with self.assertRaises(Rejected):
            lower_support_direction(outward, np.array([1., 0., 0.]), axis)

    def test_restoring_bias_tracks_signed_lateral_lean_not_tangent_sign(self):
        x = np.array([1., 0., 0.])
        axis = np.array([0., 0., 1.])
        outward = np.array([0., -1., 0.])
        np.testing.assert_allclose(restoring_relief_direction(outward, axis, x, -.35), [.5, -1., 0.])
        np.testing.assert_allclose(restoring_relief_direction(outward, axis, x, .35), [-.5, -1., 0.])
        with self.assertRaises(Rejected):
            restoring_relief_direction(outward, axis, x, .01)

    def test_preventive_relief_is_distributed_and_does_not_touch_closure_endpoint(self):
        weights = staged_relief_weights(191)
        self.assertEqual(len(weights), 191)
        self.assertEqual(weights[0], 0.)
        self.assertEqual(weights[-1], 0.)
        self.assertTrue(np.all(np.diff(weights[:9]) > 0.))
        np.testing.assert_array_equal(weights[8:17], np.ones(9))
        np.testing.assert_array_equal(weights[27:], np.zeros(164))
        with self.assertRaises(Rejected):
            staged_relief_weights(20)

    def test_contact_window_only_slows_progress_without_changing_later_commands(self):
        start = np.zeros(7)
        path = np.outer(np.arange(1, 223), np.arange(7) * .0002)
        slowed, ticks = slow_observed_contact_window(start, path)
        self.assertEqual(len(slowed), len(path) + 12)
        self.assertTrue(np.all(np.diff(ticks) > 0.))
        self.assertLess(np.diff(ticks).min(), .51)
        self.assertLessEqual(np.diff(ticks).max(), 1. + 1e-12)
        np.testing.assert_allclose(slowed[:7], path[:7])
        np.testing.assert_allclose(slowed[42:], path[30:])
        np.testing.assert_array_equal(slowed[-1], path[-1])

    def test_tail_taper_keeps_prefix_and_endpoint_and_rechecks_whole_path(self):
        pose = np.eye(4)

        def update(q):
            pose[:3, 3] = q[:3]

        model = SimpleNamespace(compute_forward_kinematics=update,
            get_link_pose=lambda _: SimpleNamespace(to_transformation_matrix=lambda: pose.copy()))
        checker = SimpleNamespace(start=np.zeros(9), indices=np.arange(7),
                                  pp=SimpleNamespace(pinocchio_model=model, move_group_link_id=0))
        path = np.zeros((222, 7))
        pair = ("bottle", "gripper_link")
        failure = PalmSweepRejected(440, 1, {pair: .00037}, pair, .00036)
        attempts = []
        with patch("full_shelf_supported_grasp.fixed_payload_support_sweep", return_value=["checked"]) as sweep:
            solved, receipt = checked_tail_relief(checker, path, pair, [], np.array([1., 0., 0.]), .05, failure, attempts)
        np.testing.assert_array_equal(solved[:215], path[:215])
        np.testing.assert_array_equal(solved[-1], path[-1])
        self.assertGreater(solved[220, 0], 0.)
        self.assertEqual(receipt, ["checked"])
        np.testing.assert_array_equal(sweep.call_args.args[-1], solved)
        collision = PalmSweepRejected(440, 1, {("fixture", "gripper_link"): .00001}, pair, .00036)
        with self.assertRaises(PalmSweepRejected):
            checked_tail_relief(checker, path, pair, [], np.array([1., 0., 0.]), .05, collision, attempts)

    def test_second_endpoint_refines_both_sides_without_changing_initial_screen(self):
        coarse = endpoint_relief_candidates()
        refined = endpoint_relief_candidates(fine=True)
        self.assertEqual(refined[:len(coarse)], coarse)
        np.testing.assert_allclose(refined[len(coarse):len(coarse) + 2], [.000075, -.000075])
        self.assertAlmostEqual(min(refined), -.00045)
        self.assertAlmostEqual(max(refined), .009)

    def test_brakes_continuously_then_holds_at_rest(self):
        recent = np.array([[0., 0.], [.0035, -.001]])
        path = braking_path(recent, .05)
        self.assertLessEqual(len(path), 12)
        self.assertTrue(approach_pace_ok(recent, path, .05))
        steps = np.diff(np.vstack([recent[-1:], path]), axis=0)
        self.assertTrue(np.all(steps[:, 0] >= 0.))
        self.assertTrue(np.all(steps[:, 1] <= 0.))
        np.testing.assert_allclose(steps[-4:], 0.)

    def test_second_replan_counts_prior_motion_and_braking_against_global_budget(self):
        moves = [{"commanded_arm_rad": [[0.] * 7] * 30},
                 {"commanded_arm_rad": [[0.] * 7] * 9, "nominal_prefix_commands": 30}]
        result = reseed_approach(None, None, None, None, None, {"moves": moves}, [], .03, command_offset=82)
        self.assertEqual(result["nominal_prefix_commands"], 30)
        self.assertEqual(result["executed_before_replan"], 121)
        self.assertEqual(result["remaining_command_budget"], 239)

    def test_retargets_axis_and_center_without_importing_axial_spin(self):
        old = np.eye(4)
        old[:3, 3] = [.5, -.25, .4]
        new = old.copy()
        new[:3, 3] += [.0004, -.0003, .0002]
        new[:3, :3] = Rotation.from_euler("xz", [1.1, 42.], degrees=True).as_matrix()
        result = rigid_axis_update(old, new) @ old
        np.testing.assert_allclose(result[:3, 2], new[:3, 2], atol=1e-12)
        np.testing.assert_allclose(result[:3, 3], new[:3, 3], atol=1e-12)
        self.assertLess(Rotation.from_matrix(result[:3, :3]).magnitude(), np.deg2rad(2.))

    def test_blend_matches_measured_start_and_new_object_relative_endpoint(self):
        old = np.repeat(np.eye(4)[None], 3, axis=0)
        old[:, 0, 3] = [.2, .3, .4]
        update = np.eye(4)
        update[1, 3] = -.001
        start = np.eye(4)
        start[0, 3] = .2005
        start[:3, :3] = Rotation.from_euler("y", .4, degrees=True).as_matrix()
        np.testing.assert_allclose(remapped_palm(old, update, start, 0.), start)
        np.testing.assert_allclose(remapped_palm(old, update, start, 1.), update @ old[-1])

    def test_large_pose_change_is_not_folded_into_a_local_replan(self):
        old = np.eye(4)
        new = np.eye(4)
        new[1, 3] = .0051
        with self.assertRaisesRegex(Rejected, "corridor"):
            rigid_axis_update(old, new)

    def test_small_change_in_non_cardinal_axes_has_no_axial_spin(self):
        old = np.eye(4)
        new = np.eye(4)
        old[:3, 2] = [.003803711033361451, .05612207426565862, .9984166688124225]
        new[:3, 2] = [.0005506098837406068, .054985585390053986, .9984869965242757]
        delta = rigid_axis_update(old, new)[:3, :3]
        np.testing.assert_allclose(delta @ old[:3, 2], new[:3, 2], atol=1e-12)
        self.assertLess(np.rad2deg(Rotation.from_matrix(delta).magnitude()), .20)


if __name__ == "__main__":
    unittest.main()
