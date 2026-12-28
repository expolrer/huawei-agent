import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_end_view96 import write_workspace_progress
from cherry_supported_workspace import (approach_observed_home, arm_resume_prefix, checked_arm_route, earlier_outward_route,
                                        inset_late_side_route, rank_side_grasp_endpoints,
                                        finish_upright_slide, join_arm_prefix, observation_family,
                                        screen_recorded_arm_route,
                                        screen_payload_prefix, screen_supported_workspace, screen_upright_detours,
                                        upright_detour_suffix)
from recovery import Rejected
from screen_supported_roll_arm96 import FINGERS, bounded_local_ik, common_closed_jaws, supported_ik_pairs


class SupportedWorkspaceTest(unittest.TestCase):
    def test_home_correction_starts_late_preserves_the_support_axis_and_reaches_measured_xy(self):
        path = np.repeat(np.eye(4)[None], 4, axis=0)
        path[:, :3, :3] = Rotation.from_euler("x", [40., 25., 12., 0.], degrees=True).as_matrix()
        path[:, 2, 3] = .58
        changed, delta = approach_observed_home(path, .115, [-.006, .003], lateral=True)
        np.testing.assert_array_equal(changed[:2], path[:2])
        np.testing.assert_array_equal(changed[:, 2], path[:, 2])
        np.testing.assert_allclose(changed[-1][:2, 3], [-.006, .003])
        np.testing.assert_allclose(delta, [-.006, .003])
        with self.assertRaises(Rejected):
            approach_observed_home(path, .115, [.1, 0.], lateral=True)

    def test_common_closure_reports_collision_in_an_outlying_family_member(self):
        family = np.repeat(np.eye(4)[None], 2, axis=0)
        family[-1, 1, 3] = .0006
        model = SimpleNamespace(compute_forward_kinematics=lambda _: None,
                                get_link_pose=lambda _: SimpleNamespace(to_transformation_matrix=lambda: np.eye(4)))
        checker = SimpleNamespace(pp=SimpleNamespace(pinocchio_model=model, move_group_link_id=0), jaws=[1, 2])

        def contacts(_checker, p, q, _tip, _request):
            if p[1, 3] > .0005 and q[1] <= .0341:
                raise Rejected("outer boundary contact")
            return {"left"}, 0.

        with patch("screen_supported_roll_arm96.pad_and_arm_contacts", side_effect=contacts):
            q, result = common_closed_jaws(checker, family[0], np.array([0., .034, .034]),
                                           np.array([.04, .04]), pose_family=family)
        self.assertIsNone(q)
        self.assertEqual(result["first_conflict"], {"hypothesis": 1})
        self.assertEqual(result["reason"], "outer boundary contact")

    def test_upright_slide_waits_and_then_samples_original_home_without_depth_or_orientation_change(self):
        path = np.repeat(np.eye(4)[None], 4, axis=0)
        path[:, :3, :3] = Rotation.from_euler("x", [40., 25., 12., 0.], degrees=True).as_matrix()
        path[:, 2, 3] = .58
        target = np.array([-.0062, .003])
        result, delta = finish_upright_slide(path, .115, target)
        np.testing.assert_array_equal(result[:len(path), 0, 3], path[:, 0, 3])
        slide = result[len(path) - 1:]
        self.assertLessEqual(max(abs(np.diff(slide[:, 0, 3]))), .00025)
        np.testing.assert_array_equal(slide[:, :3, :3], np.repeat(np.eye(3)[None], len(slide), axis=0))
        np.testing.assert_allclose(slide[:, 1:3, 3], np.tile([.003, .58], (len(slide), 1)))
        np.testing.assert_allclose(result[-1, :2, 3], target)
        self.assertAlmostEqual(delta, target[0])

    def test_upright_detour_keeps_three_phases_and_returns_to_original_depth(self):
        start = np.eye(4)
        start[:3, 3] = [.00622, .003, .58]
        path, bounds = upright_detour_suffix(start, .115, np.array([0., .003]), .002)
        np.testing.assert_allclose(path[np.array(bounds) - 1, :3, 3],
                                   [[.00622, .001, .58], [0., .001, .58], [0., .003, .58]])
        np.testing.assert_array_equal(path[:, :3, :3], np.broadcast_to(np.eye(3), path[:, :3, :3].shape))
        poses = np.concatenate((start[None], path))
        self.assertLessEqual(max(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)), .0002500001)

    def test_upright_detour_reuses_checked_roll_and_does_not_skip_blocked_first_choice(self):
        nominal = np.eye(4)
        boundary = nominal.copy()
        boundary[1, 3] = .0001
        roll = np.repeat(nominal[None], 2, axis=0)
        row = {}

        def contact(_, p):
            if p[0, 3] < -.0002 and -.0012 < p[1, 3] < -.0008:
                raise Rejected("neighbor")

        # The synthetic obstacle applies only to the lateral part before reaching the home column.
        def mid_column_contact(checker, p):
            if p[0, 3] > -.0029:
                contact(checker, p)

        with (patch("cherry_supported_workspace.check_support_envelope", return_value=.003),
              patch("cherry_supported_workspace.slot_geometry", side_effect=mid_column_contact)):
            route = screen_upright_detours(None, np.array([nominal, boundary]), roll, None, None,
                                          .115, np.array([-.003, 0.]), row, lambda _: None)
        self.assertEqual(row["roll_geometry"]["passed_hypothesis_checks"], 4)
        first, second = row["upright_detours"]
        self.assertEqual(first["blocked_segment"], "lateral")
        self.assertEqual(second["geometry"]["passed_hypothesis_checks"], 2 * second["planned_waypoints"])
        np.testing.assert_allclose(route[-1, :2, 3], [-.003, 0.])

    def test_family_retains_outside_window_and_search_margin(self):
        originals = [dict(compatible=True, head_delta_m=[.0002, -.00035, .00035], tilt_index=1),
                     dict(compatible=False, head_delta_m=[0., 0., 0.], tilt_index=3)]
        evidence = dict(fit=dict(candidates=originals, summary=dict(touches_search_boundary=True)))
        family, n = observation_family(np.eye(4), .12, evidence)
        self.assertEqual(n, 1)
        self.assertEqual(len(family), 14)
        centers = family[:, :3, 3] + .06 * family[:, :3, 2]
        np.testing.assert_allclose(centers[-1] - centers[0], originals[0]["head_delta_m"], atol=1e-10)
        self.assertGreater(np.linalg.norm(centers[-1] - centers[0]), .0005)

    def test_checked_arm_route_rejects_stale_pose_family_or_off_slot_terminal(self):
        initial = np.eye(4)
        initial[0, 3] = .006
        final = np.eye(4)
        family = np.array([initial, initial.copy()])
        family[1, 0, 3] += .001
        receipt = dict(status="supported_payload_geometry_checked", complete_payload_routes=1,
                       checked_cartesian_route_in_shelf_frame=[initial.tolist(), final.tolist()],
                       start_pose_hypotheses_in_shelf_frame=family.tolist())
        np.testing.assert_array_equal(checked_arm_route(receipt, initial, family, .115, [0., 0.]), [initial, final])
        stale_family = family.copy()
        stale_family[1, 0, 3] += .0001
        with self.assertRaisesRegex(Rejected, "fresh paired"):
            checked_arm_route(receipt, initial, stale_family, .115, [0., 0.])
        with self.assertRaisesRegex(Rejected, "standing home"):
            checked_arm_route(receipt, initial, family, .115, [.006, 0.])

    def test_arm_screen_checks_open_approach_for_entire_family_before_iks(self):
        initial = np.eye(4)
        family = np.repeat(initial[None], 2, axis=0)
        family[1, 0, 3] = .001
        path = np.repeat(initial[None], 2, axis=0)
        model = SimpleNamespace(z=[0., .115], support_points=lambda _: np.zeros((4, 3)))
        checker = SimpleNamespace(start=np.array([0., .04, .04]), indices=[0], jaws=[1, 2], place=lambda *_: None)
        candidate = dict(approach_angle_deg=-57., bilateral_checks=[dict(jaws_m=[.03, .03])],
                         approach=dict(arm_path_rad=[[0.], [.05]]))
        stages = []
        with (patch("cherry_supported_workspace.observation_family", return_value=(family, 2)),
              patch("cherry_supported_workspace.checked_arm_route", return_value=path),
              patch("cherry_supported_workspace.deck_bounds", return_value=([-1., -1.], [1., 1.])),
              patch("cherry_supported_workspace.common_closed_jaws", return_value=(checker.start, {})),
              patch("cherry_supported_workspace.verify_open_replay", side_effect=[None, Rejected("neighbor")]),
              patch("cherry_supported_workspace.roll_arm_path") as ik):
            report = screen_recorded_arm_route(checker, initial, model, np.zeros((1, 3)), None, None,
                                               [(0, candidate)], home=np.zeros(2), recorded={},
                                               progress=lambda report: stages.append(report["stage"]))
        ik.assert_not_called()
        self.assertEqual(report["grasp_candidates"][0]["open_hypotheses_checked"], 1)
        self.assertEqual(report["grasp_candidates"][0]["open_approach_rejection"], "neighbor")
        self.assertEqual(stages[-1], "arm_route_finished")

    def test_arm_resume_requires_full_sweep_evidence_and_matching_receipt(self):
        width = [.032, .032]
        geometry = dict(status="checking_roll_arm_geometry", pose_uncertainty_frame="package", checked_waypoints=2,
                        checked_samples=18, arm_path_rad=[[.1], [.2]], contact_proxy_m=0., proxy_samples=0,
                        peak_pad_depth_m=.002, peak_waypoint_position_error_m=.0001, min_checked_deck_margin_m=.003)
        both = [dict(pads=["left", "right"]) for _ in range(2)]
        trial = dict(open_hypotheses_checked=2, arm_geometry=geometry,
                     closure=dict(hypotheses_checked=2, chosen_jaws_m=width,
                                  terminal_trials=[dict(jaws_m=width, hypotheses=both)]))
        saved = dict(stage="arm_geometry", payload_receipt_sha256="payload", checked_payload_waypoints=3,
                     tested_start_hypotheses=2, grasp_candidates=[trial], closure_commands=0, righting_commands=0)
        _, _, prefix, jaws = arm_resume_prefix(saved, 3, 2, 1, "payload")
        np.testing.assert_array_equal(prefix, [[.1], [.2]])
        np.testing.assert_array_equal(jaws, width)
        with self.assertRaises(Rejected):
            arm_resume_prefix(saved, 3, 2, 1, "another-payload")
        with self.assertRaises(Rejected):
            arm_resume_prefix(saved, 3, 2, 1, "payload", require_complete=True)
        geometry.update(status="roll_arm_geometry_checked", checked_waypoints=3, checked_samples=34,
                        arm_path_rad=[[.1], [.2], [.3]])
        saved["status"] = "continuous_supported_arm_route_checked"
        arm_resume_prefix(saved, 3, 2, 1, "payload", require_complete=True)
        geometry.update(checked_waypoints=2, checked_samples=18, arm_path_rad=[[.1], [.2]])
        geometry.update(status="roll_arm_geometry_rejected", blocked_waypoint=2,
                        reason="no continuous inverse solution: IK Failed",
                        ik_collision_pairs=["Collision between target_can with mixed_shelf"])
        with self.assertRaises(Rejected):
            arm_resume_prefix(saved, 3, 2, 1, "payload")
        arm_resume_prefix(saved, 3, 2, 1, "payload", retry_support_label="target_can")
        with self.assertRaises(Rejected):
            arm_resume_prefix(saved, 3, 2, 1, "payload", retry_support_label="neighbor_can")
        geometry["checked_samples"] = 17
        with self.assertRaises(Rejected):
            arm_resume_prefix(saved, 3, 2, 1, "payload", retry_support_label="target_can")

    def test_arm_resume_counts_join_once_and_preserves_failed_boundary(self):
        previous = dict(checked_waypoints=2, checked_samples=18, arm_path_rad=[[.1], [.2]], peak_pad_depth_m=.002,
                        peak_waypoint_position_error_m=.0002, min_checked_deck_margin_m=.004)
        suffix = dict(previous, status="roll_arm_geometry_checked", arm_path_rad=[[.2], [.3]],
                      min_checked_deck_margin_m=.003)
        merged = join_arm_prefix(previous, suffix, 2, 4)
        self.assertEqual(merged["arm_path_rad"], [[.1], [.2], [.3]])
        self.assertEqual(merged["checked_samples"], 34)
        self.assertEqual(merged["status"], "checking_roll_arm_geometry")
        self.assertEqual(merged["min_checked_deck_margin_m"], .003)
        rejected = join_arm_prefix(previous, dict(checked_waypoints=0, reason="neighbor"), 2, 4)
        self.assertEqual(rejected["blocked_waypoint"], 1)
        self.assertEqual(rejected["status"], "roll_arm_geometry_rejected")
        self.assertTrue(rejected["resume_boundary_rejected"])

    def test_early_outward_arm_detour_preserves_prefix_and_recovers_home_depth(self):
        path = np.tile(np.eye(4), (40, 1, 1))
        path[:, 0, 3] = np.linspace(.020, 0., len(path))
        path[:, 1, 3] = .2
        modified = earlier_outward_route(path, 10, .002)
        np.testing.assert_array_equal(modified[:10], path[:10])
        np.testing.assert_array_equal(modified[:len(path), :3, :3], path[:, :3, :3])
        np.testing.assert_array_equal(modified[-1], path[-1])
        self.assertAlmostEqual(modified[10 + 11, 1, 3], .198)
        self.assertEqual(len(modified), len(path) + 8)
        self.assertLessEqual(max(abs(np.diff(modified[-9:, 1, 3]))), .000250001)

    def test_side_corridor_restores_lateral_position_before_home_depth(self):
        path = np.tile(np.eye(4), (40, 1, 1))
        path[:, 0, 3] = np.linspace(.035, 0., len(path))
        path[:, 1, 3] = .2
        changed = earlier_outward_route(path, 10, .002, side_clearance=.045, height=.115)
        np.testing.assert_array_equal(changed[:10], path[:10])
        np.testing.assert_array_equal(changed[-1], path[-1])
        np.testing.assert_allclose(changed[21:40, 0, 3], .045)
        np.testing.assert_allclose(changed[40:-8, 1, 3], .198)
        np.testing.assert_allclose(changed[-9:, 0, 3], 0.)
        self.assertLessEqual(max(abs(np.diff(changed[39:-8, 0, 3]))), .000250001)

    def test_late_lateral_inset_preserves_verified_prefix_and_the_final_home(self):
        path = np.tile(np.eye(4), (40, 1, 1))
        path[:, 0, 3] = np.linspace(.035, 0., len(path))
        path[:, 1, 3] = .2
        corridor = earlier_outward_route(path, 10, .002, side_clearance=.045, height=.115)
        changed = inset_late_side_route(corridor, 24, len(path), .002, .008)
        np.testing.assert_array_equal(changed[:24], corridor[:24])
        np.testing.assert_array_equal(changed[-8:], corridor[-8:])
        np.testing.assert_allclose(changed[37:40, 0, 3], .037)
        np.testing.assert_allclose(changed[40:-8, 1, 3], .198)
        self.assertLessEqual(max(abs(np.diff(changed[39:-8, 0, 3]))), .000250001)
        wider = inset_late_side_route(corridor, 24, len(path), .002, -.008)
        np.testing.assert_array_equal(wider[:24], corridor[:24])
        np.testing.assert_array_equal(wider[-8:], corridor[-8:])
        np.testing.assert_allclose(wider[37:40, 0, 3], .053)

    def test_measured_width_ranking_never_admits_a_missing_outlying_pad(self):
        model = SimpleNamespace(compute_forward_kinematics=lambda _: None,
                                get_link_pose=lambda _: SimpleNamespace(to_transformation_matrix=lambda: np.eye(4)))
        robot = SimpleNamespace(pinocchio_model=model, move_group_link_id=0)
        checker = SimpleNamespace(pp=robot, indices=[0], jaws=[1, 2], start=np.array([0., .04, .04]),
                                  place=lambda *_: None)
        family = np.tile(np.eye(4), (2, 1, 1))
        family[1, 1, 3] = -.0006

        def witness(_, package, q, _tip, _request, proxy):
            np.testing.assert_array_equal(q[1:], [.0327, .0326])
            self.assertEqual(proxy, .00030)
            if package[1, 3] < -.0005 and q[0] < .05:
                return {FINGERS[0]}, 0., True
            return set(FINGERS), .001, False

        candidates = [(i, dict(approach=dict(arm_path_rad=[[q]]))) for i, q in enumerate((.02, .08))]
        with patch("cherry_supported_workspace.verify_roll_pads", side_effect=witness):
            result = rank_side_grasp_endpoints(checker, np.eye(4), family, [.0327, .0326], candidates)
        self.assertEqual(result["accepted"], [1])
        self.assertEqual(result["candidates"][0]["blocked_hypothesis"], 1)
        self.assertEqual(result["candidates"][0]["contact_sides_at_failure"], [FINGERS[0]])
        with patch("cherry_supported_workspace.verify_roll_pads", return_value=(set(FINGERS), .001, False)) as accepted:
            forecast = rank_side_grasp_endpoints(checker, np.eye(4), family, [.0327, .0326], candidates,
                                                 hypothetical_inset_m=.00045)
        self.assertEqual(forecast["closure_commands"], 0)
        np.testing.assert_allclose(forecast["reference_jaws_m"], [.0327, .0326])
        np.testing.assert_allclose(accepted.call_args.args[2][1:], [.03225, .03215])
        with self.assertRaises(Rejected):
            rank_side_grasp_endpoints(checker, np.eye(4), family, [.0327, .0326], candidates,
                                      hypothetical_inset_m=.0007)

    def test_newly_touched_deck_needs_a_support_check_in_every_target_hypothesis(self):
        family = np.tile(np.eye(4), (2, 1, 1))
        family[1, 0, 3] = .001
        shelf = dict(obstacle="same_mixed_shelf", depth_m=.0008)
        checker = SimpleNamespace(scene=SimpleNamespace(contacts=lambda _: [shelf]))
        with patch("screen_supported_roll_arm96.check_support_envelope") as support:
            self.assertEqual(supported_ik_pairs(checker, family[0], family, None, None), {"same_mixed_shelf"})
            self.assertEqual(support.call_count, 2)
        checker.scene.contacts = lambda pose: [shelf] if pose[0, 3] < .0009 else [
            dict(obstacle="neighbor_can", depth_m=.0001)]
        with (patch("screen_supported_roll_arm96.check_support_envelope"), self.assertRaises(Rejected)):
            supported_ik_pairs(checker, family[0], family, None, None)

    def test_local_ik_preserves_locked_joints_and_refuses_unreachable_target(self):
        cursor = np.array([.0, .034, .20])
        limits = np.array([[-.05, .05], [.020, .05], [0., .30]])
        desired = np.eye(4)

        def palm(q):
            pose = np.eye(4)
            pose[0, 3] = q[0]
            return pose

        desired[0, 3] = .012
        q, details = bounded_local_ik(palm, desired, cursor, [0], limits)
        self.assertLess(details["position_error_m"], .0008)
        np.testing.assert_array_equal(q[1:], cursor[1:])
        desired[0, 3] = .06
        q, details = bounded_local_ik(palm, desired, cursor, [0], limits)
        self.assertIsNone(q)
        self.assertGreater(details["position_error_m"], .009)

    def test_joint_reserve_uses_redundancy_not_pose_error(self):
        def palm(q):
            pose=np.eye(4)
            pose[0,3]=q[0]+q[1]
            return pose
        q=np.array([.96,0.,.03])
        limits=[[-1.,1.],[-1.,1.],[0.,.04]]
        target=palm(q)
        solved,report=bounded_local_ik(palm,target,q,[0,1],limits,reserve_travel=True)
        self.assertGreater(report["reserve_rad"][0],.05)
        self.assertEqual(solved[2],q[2])
        np.testing.assert_allclose(palm(solved),target,atol=1e-7)
        target[0,3]+=1.
        self.assertIsNone(bounded_local_ik(palm,target,q,[0,1],limits,reserve_travel=True)[0])

    def test_pose_feasibility_finds_a_tradeoff_inside_both_original_gates(self):
        desired = np.eye(4)
        desired[:3, :3] = Rotation.from_euler("y", .0164).as_matrix()

        def palm(q):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler("y", q[0]).as_matrix()
            pose[0, 3] = .1 * q[0]
            return pose

        seed = np.zeros(1)
        bounds = [[-.1, .1]]
        guess, _ = bounded_local_ik(palm, desired, seed, [0], bounds)
        self.assertIsNone(guess)
        solution, report = bounded_local_ik(palm, desired, seed, [0], bounds, pose_feasibility=True)
        self.assertIsNotNone(solution)
        self.assertTrue(report["pose_feasibility_solver_used"])
        self.assertLessEqual(report["angle_error_deg"], .5)
        self.assertLessEqual(report["position_error_m"], .0008)

    def test_sweep_does_not_drop_a_member_that_fails_at_one_waypoint(self):
        nominal, alternate = np.eye(4), np.eye(4)
        alternate[0, 3] = .001
        later = nominal.copy()
        later[1, 3] = .002

        def contact(_, p):
            if p[0, 3] > .0009 and p[1, 3] > .001:
                raise Rejected("neighbor")

        with (patch("cherry_supported_workspace.check_support_envelope", return_value=.003),
              patch("cherry_supported_workspace.slot_geometry", side_effect=contact)):
            screen = screen_payload_prefix(None, np.array([nominal, alternate]), [nominal, later], None, None)
        self.assertEqual(screen["passed_waypoints"], 1)
        self.assertEqual(screen["passed_hypothesis_checks"], 3)
        self.assertEqual(screen["hypothesis"], 1)
        self.assertEqual(screen["reason"], "neighbor")

    def test_payload_only_persists_running_and_terminal_counts_without_a_grasp(self):
        path = np.repeat(np.eye(4)[None], 34, axis=0)
        path[:, :3, :3] = Rotation.from_euler("x", np.linspace(85., 0., len(path)), degrees=True).as_matrix()
        events = []
        low, high = [-1., -1.], [1., 1.]
        model = SimpleNamespace(z=[0., .12], support_points=lambda _: np.zeros((4, 3)))
        evidence = dict(fit=dict(candidates=[dict(compatible=True, head_delta_m=[0., 0., 0.], tilt_index=0)],
                                 summary=dict(touches_search_boundary=True)))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def saved(event):
                write_workspace_progress(folder, event)
                events.append(json.loads((folder / "deck_workspace_progress.json").read_text(encoding="utf-8")))

            with (patch("cherry_supported_workspace.deck_bounds", return_value=(low, high)),
                  patch("cherry_supported_workspace.supported_poses", return_value=list(zip(path, range(len(path))))),
                  patch("cherry_supported_workspace.check_support_envelope", return_value=.003),
                  patch("cherry_supported_workspace.slot_geometry"),
                  patch("cherry_supported_workspace.common_closed_jaws") as close):
                result = screen_supported_workspace(None, path[0], model, np.zeros((1, 3)), None, evidence,
                                                    (), home=np.zeros(2), payload_only=True, progress=saved)
            self.assertEqual(list(folder.iterdir()), [folder / "deck_workspace_progress.json"])
        close.assert_not_called()
        running = next(event for event in events if event["stage"] == "payload_route_running")
        self.assertEqual(running["routes"][0]["payload_geometry"]["passed_hypothesis_checks"], 32 * 14)
        self.assertEqual(events[-1]["stage"], "payload_screen_finished")
        self.assertEqual(result["complete_payload_routes"], 3)
        self.assertEqual(result["closure_commands"], 0)
        self.assertEqual(result["righting_commands"], 0)


if __name__ == "__main__":
    unittest.main()
