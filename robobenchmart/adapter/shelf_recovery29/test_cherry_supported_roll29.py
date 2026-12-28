import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_contact_audit29 import pair_gap, patch_status, world_point
from cherry_supported_roll29 import (checked_closure_sequence, choose_roll_prefix, measured_axial_family, rise_response_envelope,
                                    screen_end_refined_rolls, select_end_roll_candidate,
                                    side_slide_prefix, support_rise_directions, support_wrist_follow_rotation, supported_rise_cases,
                                    supported_roll_commands, tracked_package, upright_angle, visual_slide_response)
from recovery import Rejected
from full_shelf_recipe_close96 import checked_jaw_increment, stationary_trim_target
from screen_supported_roll_arm96 import FINGERS, verify_roll_pads


class SupportedRollPrefixTest(unittest.TestCase):
    def test_stationary_trim_has_one_bounded_step_and_requires_force_headroom(self):
        grip = (.03195 - .02) / .03
        readings = {"left": dict(force_n=.78, passes_grasp_check=True),
                    "right": dict(force_n=.66, passes_grasp_check=True)}
        self.assertAlmostEqual(stationary_trim_target(grip, readings), .0318)
        readings["right"]["force_n"] = 1.11
        with self.assertRaises(Rejected):
            stationary_trim_target(grip, readings)
        readings["right"]["force_n"] = .66
        readings["right"]["passes_grasp_check"] = False
        with self.assertRaises(Rejected):
            stationary_trim_target(grip, readings)

    def test_stationary_trim_pose_family_keeps_the_missing_pad_gate(self):
        transform = SimpleNamespace(to_transformation_matrix=lambda: np.eye(4))
        transform.inv = lambda: transform
        robot = SimpleNamespace(pinocchio_model=SimpleNamespace(compute_forward_kinematics=lambda _: None,
                                                               get_link_pose=lambda _: transform),
                                move_group_link_id=0, robot=SimpleNamespace(set_qpos=lambda *_: None))
        active = []
        patch_contact = SimpleNamespace(penetration_depth=.001, pos=np.zeros(3))
        contacts = [SimpleNamespace(link_name1="can", link_name2=finger,
                                    res=SimpleNamespace(get_contacts=lambda: [patch_contact])) for finger in FINGERS]
        world = SimpleNamespace(set_qpos_all=lambda *_: None, check_collision=lambda _: contacts if not active[-1] else contacts[:1])
        checker = SimpleNamespace(start=np.array([0., .033, .033]), jaws=[1, 2], indices=[0], pp=robot,
                                  world=world, label="can", scene=SimpleNamespace(plan_from_slot=np.eye(4)),
                                  place=lambda pose, _: active.append(bool(pose[1, 3])))
        family = np.tile(np.eye(4), (2, 1, 1))
        family[1, 1, 3] = .0006
        with self.assertRaisesRegex(Rejected, "pose_hypothesis.*1"):
            checked_jaw_increment(checker, family[0], .0328, pose_family=family)
        self.assertEqual(active, [False, True])

    def test_side_probe_does_not_rotate_or_lift_and_uses_measured_signed_motion(self):
        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("y", 90., degrees=True).as_matrix()
        path = side_slide_prefix(start, -.002)
        self.assertEqual(len(path), 5)
        np.testing.assert_array_equal(path[:, :3, :3], np.tile(start[:3, :3], (5, 1, 1)))
        np.testing.assert_array_equal(path[:, 1:3, 3], np.zeros((5, 2)))
        np.testing.assert_allclose(np.diff(path[:, 0, 3]), -.0005)
        self.assertTrue(visual_slide_response(start, path[-1], .115, -.002)["followed"])
        self.assertFalse(visual_slide_response(start, path[1], .115, -.002)["followed"])
        self.assertFalse(visual_slide_response(start, path[-1], .115, .002)["followed"])
        with self.assertRaises(Rejected):
            side_slide_prefix(start, -.003)

    def test_axial_evidence_changes_only_shelf_x_and_keeps_boundary_samples(self):
        nominal = np.eye(4)
        nominal[:3, :3] = Rotation.from_euler("y", 89., degrees=True).as_matrix()
        offsets = np.tile(np.eye(4), (3, 1, 1))
        offsets[:, 2, 3] = [-.001, .0001, .001]
        offsets[0, :3, :3] = Rotation.from_euler("x", .6, degrees=True).as_matrix()
        raw = nominal @ offsets
        result = measured_axial_family(nominal, offsets, .115, [-.0004, .0005])
        np.testing.assert_array_equal(result[:, :3, :3], raw[:, :3, :3])
        np.testing.assert_array_equal(result[:, 1:, 3], raw[:, 1:, 3])
        centers = result[:, 0, 3] + .0575 * (result[:, 0, 2] - nominal[0, 2])
        self.assertAlmostEqual(centers.min(), -.0004)
        self.assertAlmostEqual(centers.max(), .0005)

    def test_closure_sequence_checks_all_short_pairs_and_both_end_anchors(self):
        names = list("abcdefg")

        def compare(start, end, pose):
            step = (names.index(end) - names.index(start)) * .00006
            return dict(status="pair_matched", inliers=51, residual_p90_m=.001,
                        center_shift_m=step, angle_deg=0.,
                        center_slot_m=pose[:3, 3] + [step, 0., .06], signed_axis_slot=[0., 0., 1.],
                        view_support={"wrist": {"matched": 31}, "head": {"matched": 20}})

        checked = checked_closure_sequence(names, np.eye(4), compare, .12)
        self.assertEqual(checked["status"], "closure_sequence_checked")
        self.assertEqual(len(checked["sequence"]), 6)
        self.assertEqual(len(checked["anchors"]), 2)
        self.assertAlmostEqual(checked["final"]["center_shift_m"], .00036)

        def bad_anchor(start, end, pose):
            fit = compare(start, end, pose)
            if (start, end) == ("d", "g"):
                fit["center_slot_m"][0] += .0004
            return fit

        rejected = checked_closure_sequence(names, np.eye(4), bad_anchor, .12)
        self.assertIn("longer anchor", rejected["reason"])
        self.assertNotIn("final", rejected)

        def bad_pair(start, end, pose):
            fit = compare(start, end, pose)
            if (start, end) == ("c", "d"):
                fit["residual_p90_m"] = .001501
            return fit

        rejected = checked_closure_sequence(names, np.eye(4), bad_pair, .12)
        self.assertEqual(len(rejected["sequence"]), 3)
        self.assertNotIn("final", rejected)

    def test_coupled_rise_cancels_jaw_separation_without_changing_vertical_budget(self):
        jaw = np.array([-.0876, -.8340, -.5448])
        jaw /= np.linalg.norm(jaw)
        directions = support_rise_directions(jaw)
        self.assertEqual(len(directions), 3)
        self.assertAlmostEqual(float(jaw @ directions[0]), 0.)
        self.assertLess(float(jaw @ directions[1]), 0.)
        self.assertGreater(float(jaw @ directions[2]), 0.)
        for direction in directions:
            self.assertEqual(direction[2], 1.)
            self.assertLessEqual(np.linalg.norm(direction[:2]), .80)
        with self.assertRaises(Rejected):
            support_rise_directions([0., 0., 1.])
    def test_wrist_follow_uses_the_shelf_frame_and_caps_rotation(self):
        from scipy.spatial.transform import Rotation

        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("z", 32., degrees=True).as_matrix()
        end = start.copy()
        end[:3, :3] = Rotation.from_euler("x", -.4, degrees=True).as_matrix() @ start[:3, :3]
        np.testing.assert_allclose(np.rad2deg(support_wrist_follow_rotation(start, end, .5)), [-.2, 0., 0.], atol=1e-8)
        np.testing.assert_allclose(np.rad2deg(support_wrist_follow_rotation(start, end, 1.)), [-.25, 0., 0.], atol=1e-8)
        with self.assertRaises(ValueError):
            support_wrist_follow_rotation(start, end, 1.1)

    def test_supported_rise_keeps_stationary_and_intermediate_envelope(self):
        n = 64
        phi = np.linspace(0., 2 * np.pi, n, endpoint=False)
        rim = .0325*np.column_stack((np.cos(phi), np.sin(phi)))
        surface = np.concatenate([np.column_stack((rim, np.full(n, z))) for z in (0., .115)])
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("y", 90.07, degrees=True).as_matrix()
        pose[2, 3] = -(surface @ pose[:3, :3].T)[:, 2].min()
        states = supported_rise_cases(pose, surface, 0., .0006, .115)
        np.testing.assert_allclose(states[0], pose)
        self.assertGreater(len(states), 4)
        self.assertLess(upright_angle(states[-1]), 89.5)
        self.assertLess(upright_angle(pose) - upright_angle(states[-1]), .72)
        np.testing.assert_allclose([np.min((surface @ p[:3, :3].T + p[:3, 3])[:, 2]) for p in states], 0., atol=1e-9)
        initial = rise_response_envelope(states, surface, 0.)
        self.assertEqual(len(initial), 1)
        np.testing.assert_allclose(initial[0], pose)
        advancing = rise_response_envelope(states, surface, .35)
        self.assertGreater(len(advancing), 2)
        self.assertLess(upright_angle(advancing[-1]), upright_angle(pose))
        self.assertGreater(upright_angle(advancing[-1]), upright_angle(states[-1]))
        np.testing.assert_allclose([np.min((surface @ p[:3, :3].T + p[:3, 3])[:, 2]) for p in advancing], 0., atol=1e-9)

    def test_contact_proxy_does_not_replace_measured_joint_collision_check(self):
        checker = SimpleNamespace(jaws=[7, 8])
        measured = np.r_[np.arange(7.), .032, .033]
        both = set(FINGERS)
        with patch("screen_supported_roll_arm96.pad_and_arm_contacts", side_effect=[(set(), .0), (both, .001)]) as sweep:
            observed, peak, used = verify_roll_pads(checker, np.eye(4), measured, np.eye(4), None, .0003)
            self.assertEqual((observed, peak, used), (both, .001, True))
            np.testing.assert_allclose(sweep.call_args_list[0].args[2], measured)
            np.testing.assert_allclose(sweep.call_args_list[1].args[2], np.r_[measured[:7], .0317, .0327])
            np.testing.assert_allclose(measured[7:], [.032, .033])

    def test_contact_proxy_cannot_bypass_a_new_collision_or_overrun_its_budget(self):
        checker = SimpleNamespace(jaws=[7, 8])
        q = np.r_[np.zeros(7), .032, .033]
        with patch("screen_supported_roll_arm96.pad_and_arm_contacts", side_effect=Rejected("arm hits stock")) as sweep:
            with self.assertRaises(Rejected):
                verify_roll_pads(checker, np.eye(4), q, np.eye(4), None, .0003)
            sweep.assert_called_once()
            with self.assertRaises(ValueError):
                verify_roll_pads(checker, np.eye(4), q, np.eye(4), None, .00031)
    def test_roll_segment_starts_and_stops_within_physical_pace_limits(self):
        route = np.vstack((np.zeros(7), np.full(7, .01735)))
        values = supported_roll_commands(route)
        bounded = np.vstack((route[0], route[0], values, values[-1]))
        np.testing.assert_allclose(values[-1], route[-1])
        self.assertLess(np.max(abs(np.diff(bounded, axis=0))) / .05, .09)
        self.assertLess(np.max(abs(np.diff(bounded, n=2, axis=0))) / .05**2, .25)

    def test_live_probe_only_selects_a_candidate_that_passed_the_supported_path(self):
        screen = dict(candidates=[dict(candidate_index=2, status="supported_prefix_geometry_checked"),
                                  dict(candidate_index=3, status="grasp_and_hover_geometry_checked")])
        candidates = [(2, dict(approach=dict(arm_path_rad=[0] * 6))),
                      (3, dict(approach=dict(arm_path_rad=[0] * 2)))]
        self.assertEqual(select_end_roll_candidate(screen, candidates)[0], 2)
        with self.assertRaises(Rejected):
            select_end_roll_candidate(screen, [candidates[1]])

    def test_probe_prefers_worst_case_pad_clearance_over_shorter_approach(self):
        def candidate(steps, left):
            return dict(approach=dict(arm_path_rad=[0] * steps), bilateral_checks=[
                dict(pad_depths_m={"l_gripper_finger_link": [x], "r_gripper_finger_link": [.014]}) for x in left])

        candidates = [(7, candidate(51, [.017, .018, .019])), (13, candidate(57, [.016, .017, .014])),
                      (14, candidate(57, [.014, .016, .023])), (20, candidate(49, [.000, .000, .000]))]
        screen = dict(candidates=[dict(candidate_index=i, status="supported_prefix_geometry_checked")
                                  for i in (7, 13, 14)])
        self.assertEqual(select_end_roll_candidate(screen, candidates)[0], 7)
        self.assertEqual(select_end_roll_candidate(screen, candidates, prefer_pad_interior=True)[0], 13)

    def test_support_comparison_still_requires_verified_prefix(self):
        candidates = [(1, dict(approach_angle_deg=-51., approach=dict(arm_path_rad=[0]*35))),
                      (2, dict(approach_angle_deg=-45., approach=dict(arm_path_rad=[0]*40))),
                      (3, dict(approach_angle_deg=-42., approach=dict(arm_path_rad=[0]*30)))]
        screen = dict(candidates=[dict(candidate_index=i, status="supported_prefix_geometry_checked")
                                  for i in (1, 2)])
        self.assertEqual(select_end_roll_candidate(screen, candidates, prefer_support_tilt=True)[0], 2)

    def test_comparison_angle_cannot_fall_back_or_bypass_prefix(self):
        rows = [(i, dict(approach_angle_deg=angle, approach=dict(arm_path_rad=[0] * steps)))
                for i, angle, steps in ((1, -57., 51), (2, -60., 54), (3, -60., 12))]
        screen = dict(candidates=[dict(candidate_index=i, status="supported_prefix_geometry_checked")
                                  for i in (1, 2)])
        self.assertEqual(select_end_roll_candidate(screen, rows, comparison_angle=-60.)[0], 2)
        with self.assertRaises(Rejected):
            select_end_roll_candidate(screen, [rows[0], rows[2]], comparison_angle=-60.)

    def test_blocked_air_carry_does_not_skip_the_supported_grasp_screen(self):
        row = dict(approach_angle_deg=-57., approach=dict(arm_path_rad=[[0.] * 7]),
                   bilateral_checks=[dict(jaws_m=[.03, .03])], carry_preview=dict(status="carry_blocked"))
        checker = SimpleNamespace(start=np.zeros(9), indices=np.arange(7), jaws=[7, 8])
        model = SimpleNamespace(z=np.array([0., .1]), support_points=lambda _: np.zeros((6, 3)))
        nominal = np.array([[0., 0., 0.], [0., 0., .1]])
        with (patch("cherry_supported_roll29.deck_bounds", return_value=(np.zeros(2), np.ones(2))),
              patch("cherry_supported_roll29.verify_open_replay", return_value=[20]) as opened,
              patch("cherry_supported_roll29.common_closed_jaws", return_value=(None, dict(reason="unsafe")))):
            result = screen_end_refined_rolls(checker, np.eye(4), model, nominal, None, [(9, row)])
        opened.assert_called_once()
        self.assertEqual(result["candidates"][0]["common_closure"]["reason"], "unsafe")
        self.assertEqual(result["closure_commands"], 0)

    def test_contact_audit_classifies_inner_pad_in_the_shared_tip_frame(self):
        transform = np.eye(4)
        transform[2, 3] = -.10
        inner = world_point(transform, [.02, .03, .125])
        outside = world_point(transform, [.02, .03, .128])
        self.assertEqual(patch_status([]), "no_contact")
        self.assertEqual(patch_status([dict(tip_m=outside)]), "outside_inner_pad")
        self.assertEqual(patch_status([dict(tip_m=inner)]), "inner_pad")

    def test_contact_audit_distinguishes_gap_from_overlap(self):
        from mplib import Pose
        from mplib.collision_detection.fcl import Box, CollisionObject, FCLObject

        def box(name, x):
            return FCLObject(name, Pose(p=[x, 0., 0.]), [CollisionObject(Box(.01, .01, .01))], [Pose()])

        finger = box("finger", 0.)
        clear = pair_gap(finger, box("can", .01125), np.eye(4))
        self.assertEqual(clear["status"], "separated")
        self.assertAlmostEqual(clear["gap_m"], .00125, places=8)
        overlap = pair_gap(finger, box("can", .0095), np.eye(4))
        self.assertEqual(overlap["status"], "overlap")
        self.assertEqual(overlap["patch_status"], "inner_pad")
        self.assertAlmostEqual(max(p["depth_m"] for p in overlap["contacts"]), .0005, places=8)

    def test_closure_tracking_requires_independent_views_and_low_residual(self):
        tracking = dict(status="pair_matched", inliers=80, residual_p90_m=.0012,
                        signed_axis_slot=[1., 0., 0.], center_slot_m=[.5, 0., .1],
                        view_support={"wrist": {"matched": 50}, "head": {"matched": 8}})
        pose = tracked_package(tracking, .12)
        np.testing.assert_allclose(pose[:3, 3], [.44, 0., .1])
        with self.assertRaises(Rejected):
            tracked_package(dict(tracking, view_support={"wrist": {"matched": 50}}), .12)
        with self.assertRaises(Rejected):
            tracked_package(dict(tracking, residual_p90_m=.0016), .12)

    def test_stops_at_first_rotation_and_checks_the_entire_slide(self):
        initial = np.eye(4)
        initial[:3, :3] = Rotation.from_euler("y", 75., degrees=True).as_matrix()
        first = initial.copy()
        first[0, 3] -= .001
        turning = first.copy()
        turning[:3, :3] = Rotation.from_euler("y", 74., degrees=True).as_matrix()

        def poses(*args, **kwargs):
            for pose in (initial, first, turning):
                yield pose, None
            raise Rejected("later angles are not part of the checked prefix")

        def collision_check(path):
            np.testing.assert_array_equal(path, [initial, first, turning])
            return dict(status="roll_arm_geometry_checked")

        with patch("cherry_supported_roll29.supported_poses", side_effect=poses):
            path, checked, attempts = choose_roll_prefix(initial, None, 0., collision_check)
        self.assertEqual(checked["status"], "roll_arm_geometry_checked")
        self.assertEqual(len(path), 3)
        self.assertEqual(len(attempts), 1)

    def test_near_level_can_subdivides_the_contact_switch_without_reducing_verified_motion(self):
        poses = np.repeat(np.eye(4)[None], 7, axis=0)
        poses[:, :3, :3] = Rotation.from_euler("y", np.arange(90.07, 88.8, -.2)[:7], degrees=True).as_matrix()
        with patch("cherry_supported_roll29.supported_poses",
                   return_value=iter((pose, None) for pose in poses)) as generate:
            result, _, attempts = choose_roll_prefix(poses[0], None, 0.,
                lambda _: dict(status="roll_arm_geometry_checked"))
        self.assertEqual(generate.call_args.kwargs["max_step_deg"], .2)
        self.assertEqual(len(result), 6)
        self.assertGreaterEqual(attempts[0]["predicted_change_deg"], .9)


if __name__ == "__main__":
    unittest.main()
