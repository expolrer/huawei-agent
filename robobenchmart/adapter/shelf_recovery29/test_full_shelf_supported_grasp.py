from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from full_shelf_supported_grasp import (blend_height_displacement, catalog_palm_anchor, check_supported_jaws, fixed_payload_support_sweep,
                                      guarded_feedback_prefix, opening_progress, orientation_before_lowering, pad_contact_center,
                                      screen_static_endpoint, short_outward_replan)
from full_shelf_supported_wrist import adaptive_support_nodes, paced_support_spline, slow_segments
from recovery import Rejected
from shared_exit import SharedExitCheck


class PalmSupportSweepTest(unittest.TestCase):
    def setUp(self):
        self.pair = ("bottle", "gripper_link")
        self.checker = SimpleNamespace(start=np.zeros(9), indices=np.arange(7),
                                       world=SimpleNamespace(set_qpos_all=Mock()), place=Mock())
        self.variants = [(np.eye(4), .00055)] * 3
        self.path = np.full((3, 7), .001)

    def test_every_pose_and_interpolated_midpoint_must_retain_support(self):
        with patch("full_shelf_supported_grasp.contact_depths", return_value={self.pair: .00025}) as contacts:
            out = fixed_payload_support_sweep(self.checker, self.pair, self.variants, self.path)
        self.assertEqual([x["samples"] for x in out], [6, 6, 6])
        self.assertEqual(contacts.call_count, 18)

    def test_staged_path_delays_lateral_motion_but_preserves_terminal(self):
        self.assertEqual(opening_progress(.2, True), 0.)
        self.assertEqual(opening_progress(.2, False), .2)
        self.assertEqual(opening_progress(1., True), 1.)

    def test_height_constraint_projects_onto_actual_shelf_plane(self):
        up = np.array([0., .6, .8])
        delta = np.array([.001, .002, -.004])
        constrained = blend_height_displacement(delta, up, 0.)
        self.assertAlmostEqual(constrained @ up, 0.)
        np.testing.assert_allclose(blend_height_displacement(delta, up, 1.), delta)
        self.assertAlmostEqual(constrained[0], delta[0])

    def test_orientation_finishes_before_height_change_begins(self):
        np.testing.assert_allclose(orientation_before_lowering(.60), (1., 1., 0.))
        np.testing.assert_allclose(orientation_before_lowering(.80), (1., 1., .5))
        self.assertEqual(orientation_before_lowering(.15)[2], 0.)

    def test_feedback_does_not_command_another_chunk_after_visual_tipping(self):
        from pathlib import Path

        hold = SimpleNamespace(env=SimpleNamespace(get_obs=lambda: None, actors={"products": {}}),
                               joints_now=lambda: np.zeros(13))
        fit = dict(origin_m=[0., 0., 0.], upright=[0., 0., 1.])
        moved = dict(catalog_pose=dict(fit, upright=[.02, 0., 1.]))
        stubs = dict(matrix=lambda _: np.eye(4), SharedExitCheck=Mock(return_value=self.checker),
                     palm_hypotheses=Mock(return_value=(self.pair, self.variants)),
                     fixed_payload_support_sweep=Mock(return_value=[]),
                     execute_checked=Mock(return_value=dict(status="supported_pivot_executed", still_supported_by_arm=True,
                                                             arm_commands=6)),
                     capture=Mock(), sensor_views=Mock(), observe_with_prior=Mock(return_value=(moved, [], None)))
        with patch.multiple("full_shelf_supported_grasp", **stubs):
            result = guarded_feedback_prefix(hold, None, None, None, None, None, None, Path("unused"),
                                             planner=None, fit=fit, path=np.zeros((24, 7)))
        self.assertEqual(result["status"], "staged_feedback_prefix_guarded")
        self.assertIn("lateral tipping", result["reason"])
        self.assertEqual(len(result["moves"]), 1)
        self.assertEqual(stubs["execute_checked"].call_count, 1)

    def test_lookahead_shortens_step_batches_and_preserves_contact_reserve(self):
        from pathlib import Path

        hold = SimpleNamespace(env=SimpleNamespace(get_obs=lambda: None, actors={"products": {}}),
                               joints_now=lambda: np.zeros(13))
        fit = dict(origin_m=[0., 0., 0.], upright=[0., 0., 1.])
        tilt = dict(catalog_pose=dict(fit, upright=[.003, 0., 1.]))

        def motion(_hold, _shelf, _target, commands, **_kwargs):
            return dict(status="supported_pivot_executed", still_supported_by_arm=True, arm_commands=len(commands))

        stubs = dict(matrix=lambda _: np.eye(4), SharedExitCheck=Mock(return_value=self.checker),
                     palm_hypotheses=Mock(return_value=(self.pair, self.variants)),
                     fixed_payload_support_sweep=Mock(return_value=[]), execute_checked=Mock(side_effect=motion),
                     capture=Mock(), sensor_views=Mock(), observe_with_prior=Mock(return_value=(tilt, [], None)))
        with patch.multiple("full_shelf_supported_grasp", **stubs):
            out = guarded_feedback_prefix(hold, None, None, None, None, None, None, Path("unused"), planner=None,
                                          fit=fit, path=np.zeros((12, 7)), contact_lookahead=True)
        self.assertEqual([row["motion"]["arm_commands"] for row in out["moves"]], [6, 3, 3])
        self.assertEqual([call.kwargs["margin_m"] for call in stubs["fixed_payload_support_sweep"].call_args_list],
                         [0., .000035, .000035])
        stubs["execute_checked"].reset_mock()
        with patch.multiple("full_shelf_supported_grasp", **stubs):
            out = guarded_feedback_prefix(hold, None, None, None, None, None, None, Path("unused"), planner=None,
                                          fit=fit, path=np.zeros((7, 7)), frame_index=134, contact_lookahead=True,
                                          single_step_from=137)
        self.assertEqual([row["first_command"] for row in out["moves"]], [135, 137, 138, 139, 140, 141])
        self.assertEqual([bool(c.kwargs.get("trace_palm")) for c in stubs["execute_checked"].call_args_list],
                         [False, True, True, True, True, True])

    def test_predictive_margin_does_not_relax_contact_cap(self):
        with patch("full_shelf_supported_grasp.contact_depths", return_value={self.pair: .00053}):
            fixed_payload_support_sweep(self.checker, self.pair, self.variants, self.path)
            with self.assertRaises(Rejected):
                fixed_payload_support_sweep(self.checker, self.pair, self.variants, self.path, margin_m=.000035)

    def test_preventive_depth_reserve_commits_only_a_checked_continuous_correction(self):
        from pathlib import Path

        hold = SimpleNamespace(env=SimpleNamespace(get_obs=lambda: None, actors={"products": {}}, control_timestep=.05),
                               joints_now=lambda: np.zeros(13))
        fit = dict(origin_m=[0., 0., 0.], upright=[0., 0., 1.])
        candidate = np.zeros((1, 7))
        candidate[0, 0] = -.00004
        stubs = dict(matrix=lambda _: np.eye(4), SharedExitCheck=Mock(return_value=self.checker),
                     palm_hypotheses=Mock(return_value=(self.pair, self.variants)),
                     fixed_payload_support_sweep=Mock(side_effect=[[{"peak_palm_depth_m": .000415}],
                                                                   [{"peak_palm_depth_m": .00039}]]),
                     short_outward_replan=Mock(return_value=(candidate, {"final_offset_m": [-.00004, 0., 0.]})),
                     execute_checked=Mock(return_value=dict(status="supported_pivot_executed", arm_commands=1,
                                                             still_supported_by_arm=True)),
                     capture=Mock(), sensor_views=Mock(), observe_with_prior=Mock(return_value=({"catalog_pose": fit}, [], None)))
        with patch.multiple("full_shelf_supported_grasp", **stubs):
            result = guarded_feedback_prefix(hold, None, None, None, None, None, None, Path("unused"), planner=None,
                fit=fit, path=np.zeros((2, 7)), allow_outward_replan=True, single_step_from=1, preventive_contact=True)
        self.assertEqual(result["status"], "staged_feedback_prefix_verified")
        self.assertEqual(stubs["short_outward_replan"].call_count, 2)
        self.assertEqual(stubs["short_outward_replan"].call_args.kwargs["target_peak_m"], .00042)
        np.testing.assert_allclose(stubs["execute_checked"].call_args.args[-1], candidate)

    def test_outward_replan_is_horizontal_and_must_pass_full_support_sweep(self):
        checker = self.checker
        checker.scene = SimpleNamespace(plan_from_slot=np.eye(4))
        fk = SimpleNamespace()
        fk.compute_forward_kinematics = lambda q: setattr(fk, "q", q)

        def transform():
            result = np.eye(4)
            result[:3, 3] = fk.q[:3] + [.25, 0., .2]
            return result

        fk.get_link_pose = lambda _: SimpleNamespace(to_transformation_matrix=transform)
        checker.pp = SimpleNamespace(pinocchio_model=fk, move_group_link_id=0)
        q = np.zeros((6, 7))
        fit = dict(origin_m=[0., 0., .1], upright=[0., 0., 1.])
        with patch("full_shelf_supported_grasp.fixed_payload_support_sweep",
                   side_effect=[Rejected("still too deep"), [dict(samples=12)]]) as sweep:
            adjusted, audit = short_outward_replan(checker, q, q[:2], .05, fit, self.pair, self.variants)
        self.assertEqual(sweep.call_count, 2)
        self.assertAlmostEqual(adjusted[-1, 0], .00008)
        np.testing.assert_allclose(adjusted[:, 1:], 0.)
        self.assertEqual(audit["outward_relief_m"], .00008)

    def test_missing_deep_or_additional_contact_aborts(self):
        for invalid in ({}, {self.pair: .00056}, {self.pair: .0002, ("bottle", "finger"): .0001}):
            with self.subTest(invalid=invalid), patch("full_shelf_supported_grasp.contact_depths",
                                                     return_value=invalid):
                with self.assertRaises(Rejected):
                    fixed_payload_support_sweep(self.checker, self.pair, self.variants, self.path)

    def test_outward_compensation_preserves_cap_without_allowing_deeper_contact(self):
        checker = self.checker
        acm = SimpleNamespace(set_entry=Mock())
        checker.world.get_allowed_collision_matrix = Mock(return_value=acm)
        checker.place.side_effect = lambda _, q: setattr(checker.world, "arm", q.copy())

        def inverse(goal, seed, *_a, **_kw):
            q = seed.copy()
            q[0] = goal.p[0]
            return "Success", q

        checker.pp = SimpleNamespace(IK=inverse)
        module = SimpleNamespace(Pose=lambda **kw: SimpleNamespace(**kw))

        def measured_depth(world):
            return {self.pair: .0003 - world.arm[0]}

        def shifted(_):
            goal = np.eye(4)
            goal[0, 3] = -.0011
            return goal

        args = (checker, np.eye(4), checker.start, np.zeros(9, dtype=bool), shifted,
                np.array([1., 0., 0.]), self.pair)
        with patch.dict("sys.modules", {"mplib": module}), patch("full_shelf_supported_wrist.contact_depths",
                                                               side_effect=measured_depth):
            unchanged, _ = adaptive_support_nodes(*args, fractions=(1.,))
            corrected, rows = adaptive_support_nodes(*args, fractions=(1.,), max_outward_m=.0032)
        self.assertEqual(unchanged, [])
        self.assertEqual(len(corrected), 1)
        self.assertAlmostEqual(rows[0]["inset_m"], -.0011)
        self.assertAlmostEqual(corrected[0][0], 0.)

    def test_refines_joint_branch_without_relaxing_step_limit(self):
        checker = self.checker
        checker.world.get_allowed_collision_matrix = Mock(return_value=SimpleNamespace(set_entry=Mock()))

        def inverse(goal, seed, *_a, **_kw):
            q = seed.copy()
            q[0] = goal.p[0]
            return "Success", q

        def pose_at(u):
            pose = np.eye(4)
            pose[0, 3] = .10 * u
            return pose

        checker.pp = SimpleNamespace(IK=inverse)
        mplib = SimpleNamespace(Pose=lambda **kw: SimpleNamespace(**kw))
        args = (checker, np.eye(4), checker.start, np.zeros(9, dtype=bool), pose_at, np.array([1., 0., 0.]), self.pair)
        with patch.dict("sys.modules", {"mplib": mplib}), patch("full_shelf_supported_wrist.contact_depths",
                                                               return_value={self.pair: .0003}):
            blocked, _ = adaptive_support_nodes(*args, fractions=(1.,))
            nodes, audit = adaptive_support_nodes(*args, fractions=(1.,), max_branch_bisections=2)
        self.assertFalse(blocked)
        self.assertTrue(audit[0]["subdivided"])
        self.assertEqual(len(nodes), 2)
        self.assertLessEqual(np.max(abs(np.diff(np.vstack((np.zeros(7), nodes)), axis=0))), .07)

    def test_contact_bracket_refines_between_lost_and_excessive_support(self):
        checker = self.checker
        checker.world.get_allowed_collision_matrix = Mock(return_value=SimpleNamespace(set_entry=Mock()))
        checker.place.side_effect = lambda pose, q: setattr(checker.world, "depth", .00028 + .01 * pose[0, 3] - 2 * q[0])

        def inverse(goal, seed, *_a, **_kw):
            q = seed.copy()
            q[0] = goal.p[0]
            return "Success", q

        target = np.eye(4)
        target[0, 3] = .000175
        checker.pp = SimpleNamespace(IK=inverse)
        mplib = SimpleNamespace(Pose=lambda **kw: SimpleNamespace(**kw))
        args = (checker, np.eye(4), checker.start, np.zeros(9, dtype=bool), lambda _: target.copy(),
                np.array([1., 0., 0.]), self.pair)
        with patch.dict("sys.modules", {"mplib": mplib}), patch("full_shelf_supported_wrist.contact_depths",
                 side_effect=lambda w: {self.pair: w.depth} if w.depth > 0. else {}):
            blocked, _ = adaptive_support_nodes(*args, fractions=(1.,), max_outward_m=.0032)
            nodes, audit = adaptive_support_nodes(*args, fractions=(1.,), max_outward_m=.0032,
                                                  refine_contact_depths=True)
        self.assertFalse(blocked)
        self.assertEqual(len(nodes), 1)
        self.assertEqual(audit[0]["contact_depth_refinements"], 1)
        self.assertAlmostEqual(nodes[0][0], 0.)

    def test_headroom_is_required_between_endpoints(self):
        checker = self.checker
        checker.world.get_allowed_collision_matrix = Mock(return_value=SimpleNamespace(set_entry=Mock()))
        checker.place.side_effect = lambda _, q: setattr(checker.world, "depth", .0003 - q[0])
        target = np.eye(4)
        target[0, 3] = -.000068

        def inverse(goal, seed, *_a, **_kw):
            q = seed.copy()
            q[0] = goal.p[0]
            return "Success", q

        checker.pp = SimpleNamespace(IK=inverse)
        mplib = SimpleNamespace(Pose=lambda **kw: SimpleNamespace(**kw))
        args = (checker, np.eye(4), checker.start, np.zeros(9, dtype=bool), lambda _: target.copy(),
                np.array([1., 0., 0.]), self.pair)
        with patch.dict("sys.modules", {"mplib": mplib}), patch("full_shelf_supported_wrist.contact_depths",
                 side_effect=lambda w: {self.pair: w.depth}):
            regular, _ = adaptive_support_nodes(*args, fractions=(.5,), exact_pose=True)
            blocked, _ = adaptive_support_nodes(*args, fractions=(.5,), exact_pose=True, support_headroom_m=.00002)
            endpoint, _ = adaptive_support_nodes(*args, fractions=(1.,), exact_pose=True, support_headroom_m=.00002)
        self.assertEqual(len(regular), 1)
        self.assertFalse(blocked)
        self.assertEqual(len(endpoint), 1)

    def test_pinned_terminal_does_not_switch_to_an_unverified_relief(self):
        checker = self.checker
        checker.world.get_allowed_collision_matrix = Mock(return_value=SimpleNamespace(set_entry=Mock()))
        checker.place.side_effect = lambda _, q: setattr(checker.world, "depth", .0003 - q[0])

        def inverse(goal, seed, *_a, **_kw):
            q = seed.copy()
            q[0] = goal.p[0]
            return "Success", q

        target = np.eye(4)
        target[0, 3] = -.00035
        checker.pp = SimpleNamespace(IK=inverse)
        mplib = SimpleNamespace(Pose=lambda **kw: SimpleNamespace(**kw))
        args = (checker, np.eye(4), checker.start, np.zeros(9, dtype=bool), lambda _: target.copy(),
                np.array([1., 0., 0.]), self.pair)
        with patch.dict("sys.modules", {"mplib": mplib}), patch("full_shelf_supported_wrist.contact_depths",
                 side_effect=lambda w: {self.pair: w.depth}):
            free, _ = adaptive_support_nodes(*args, fractions=(1.,), max_outward_m=.0032, terminal_relief_m=.00028)
            pinned, _ = adaptive_support_nodes(*args, fractions=(1.,), max_outward_m=.0032,
                                                terminal_relief_m=.00028, pin_terminal=True)
            blocked, _ = adaptive_support_nodes(*args, fractions=(1.,), max_outward_m=.0032,
                                                  terminal_relief_m=.00021, pin_terminal=True,
                                                  refine_contact_depths=True)
        self.assertAlmostEqual(free[0][0], 0.)
        self.assertAlmostEqual(pinned[0][0], -.00007)
        self.assertFalse(blocked)

    def test_contact_gap_refinement_never_accepts_the_unchecked_tail(self):
        checker = self.checker
        checker.world.get_allowed_collision_matrix = Mock(return_value=SimpleNamespace(set_entry=Mock()))
        checker.place.side_effect = lambda _, q: setattr(checker.world, "arm", q.copy())

        def inverse(goal, seed, *_a, **_kw):
            q = seed.copy()
            q[0] = goal.p[0]
            return "Success", q

        def pose_at(u):
            pose = np.eye(4)
            pose[0, 3] = .001 * u
            return pose

        checker.pp = SimpleNamespace(IK=inverse)
        mplib = SimpleNamespace(Pose=lambda **kw: SimpleNamespace(**kw))
        args = (checker, np.eye(4), checker.start, np.zeros(9, dtype=bool), pose_at, np.array([1., 0., 0.]), self.pair)
        with patch.dict("sys.modules", {"mplib": mplib}), patch("full_shelf_supported_wrist.contact_depths",
                 side_effect=lambda w: {self.pair: .0003} if w.arm[0] <= .0006 else {}):
            nodes, audit = adaptive_support_nodes(*args, fractions=(1.,), exact_pose=True,
                                                  max_branch_bisections=2, refine_contact_gaps=True)
        self.assertTrue(audit[0]["due_to_contact_gap"])
        self.assertEqual(len(nodes), 1)
        self.assertAlmostEqual(nodes[0][0], .0005)
        self.assertIn("reason", audit[-1])

    def test_continuous_support_spline_reduces_stops_without_increasing_dynamics(self):
        start = np.zeros(7)
        nodes = np.outer(np.arange(1, 21) * .035, np.linspace(-1., .6, 7))
        dt = .05
        path = paced_support_spline(start, nodes, dt)
        commands = np.vstack((start, start, path, path[-1]))
        self.assertLess(len(path), len(slow_segments(start, nodes, dt)))
        self.assertLessEqual(np.max(abs(np.diff(commands, axis=0))) / dt, .088 + 1e-9)
        self.assertLessEqual(np.max(abs(np.diff(commands, n=2, axis=0))) / dt**2, .248 + 1e-9)
        np.testing.assert_allclose(path[-1], nodes[-1])

    def test_local_retiming_cannot_trade_speed_budget_for_fewer_commands(self):
        start = np.zeros(7)
        nodes = np.zeros((12, 7))
        nodes[:, 0] = np.linspace(.025, .300, 12)
        nodes[:, 3] = np.r_[np.linspace(.004, .040, 5), np.linspace(.039, .022, 7)]
        dt = .05
        baseline = paced_support_spline(start, nodes, dt)
        local = paced_support_spline(start, nodes, dt, local_timing=True)
        q = np.vstack((start, start, local, local[-1]))
        self.assertLessEqual(len(local), len(baseline))
        self.assertLessEqual(np.max(abs(np.diff(q, axis=0))) / dt, .088 + 1e-9)
        self.assertLessEqual(np.max(abs(np.diff(q, n=2, axis=0))) / dt**2, .248 + 1e-9)
        np.testing.assert_allclose(local[-1], nodes[-1])

    def test_anchor_is_computed_from_only_the_compact_palm_contact(self):
        def hit(left, right, points):
            return SimpleNamespace(link_name1=left, link_name2=right,
                                   res=SimpleNamespace(get_contacts=lambda: [SimpleNamespace(pos=p) for p in points]))

        palm = hit(*self.pair, [[.20, .20, .20], [.22, .20, .20]])
        unrelated = hit("finger", "shelf", [[1., 1., 1.]])
        self.checker.world.check_collision = Mock(return_value=[palm, unrelated])
        with patch.dict("sys.modules", {"mplib.collision_detection.fcl": SimpleNamespace(
                CollisionRequest=lambda **_kw: object())}):
            np.testing.assert_allclose(catalog_palm_anchor(self.checker, np.eye(4), self.pair), [.21, .20, .20])
            self.checker.world.check_collision.return_value = [hit(*self.pair, [[0., 0., 0.], [.1, .1, .1]])]
            with self.assertRaises(Rejected):
                catalog_palm_anchor(self.checker, np.eye(4), self.pair)

    def test_terminal_centering_still_requires_three_pad_checks(self):
        checker = self.checker
        checker.world.get_allowed_collision_matrix = Mock(return_value=SimpleNamespace(set_entry=Mock()))
        checker.place.side_effect = lambda _, q: setattr(checker.world, "arm", q.copy())

        def inverse(goal, seed, *_a, **_kw):
            q = seed.copy()
            q[:3] = goal.p
            return "Success", q

        def pads(_pose, q, _radius, **_kw):
            if abs(q[1] - .0005) > 1e-7:
                raise Rejected("one tip contacts before the opposing pad")
            return dict(jaws_m=[.034, .034])

        checker.pp = SimpleNamespace(IK=inverse)
        checker.pad_contact = Mock(side_effect=pads)
        module = SimpleNamespace(Pose=lambda **kw: SimpleNamespace(**kw))
        with patch.dict("sys.modules", {"mplib": module}), patch("full_shelf_supported_grasp.contact_depths",
                                                                 return_value={self.pair: .0003}):
            result = screen_static_endpoint(checker, np.eye(4), np.eye(4), np.array([1., 0., 0.]), self.pair,
                                            self.variants, np.zeros(9, dtype=bool), .034, jaw_center_search=True)
        self.assertEqual(result["status"], "static_endpoint_checked")
        self.assertAlmostEqual(result["jaw_lateral_m"], .0005)
        self.assertEqual(len(result["pads"]), 3)

    def test_dense_closure_finds_a_narrow_bilateral_window_without_increasing_depth_cap(self):
        checker = self.checker
        checker.label = "bottle"
        checker.jaws = [7, 8]
        geometry = SimpleNamespace(to_transformation_matrix=lambda: np.eye(4))
        fk = SimpleNamespace(compute_forward_kinematics=Mock(),
                             get_link_pose=lambda _: SimpleNamespace(inv=lambda: geometry))
        checker.pp = SimpleNamespace(pinocchio_model=fk, move_group_link_id=0, robot=SimpleNamespace(
            set_qpos=lambda q, _: setattr(checker.world, "opening", q[7])))

        def hit(name, depth):
            return SimpleNamespace(link_name1=checker.label, link_name2=name,
                                   res=SimpleNamespace(get_contacts=lambda: [SimpleNamespace(
                                       penetration_depth=depth, pos=[0., 0., 0.])]))

        def contacts(_):
            q = checker.world.opening
            hits = []
            if q <= .038:
                hits.append(hit("r_gripper_finger_link", .038 - q))
            if q <= .0352:
                hits.append(hit("l_gripper_finger_link", .0352 - q))
            return hits

        checker.world.check_collision = contacts
        terminal = np.r_[np.zeros(7), .05, .05]
        with patch.dict("sys.modules", {"mplib.collision_detection.fcl": SimpleNamespace(
                CollisionRequest=lambda **_kw: object())}):
            with self.assertRaisesRegex(Rejected, "penetration"):
                SharedExitCheck.pad_contact(checker, np.eye(4), terminal, .031)
            result = SharedExitCheck.pad_contact(checker, np.eye(4), terminal, .031, max_jaw_step_m=.00015)
        self.assertEqual(set(result["pad_depths_m"]), {"l_gripper_finger_link", "r_gripper_finger_link"})
        self.assertGreaterEqual(result["jaws_m"][0], .035)
        self.assertLessEqual(result["jaws_m"][0], .0352)

    def test_long_screen_preserves_coarse_samples_and_depth_limit(self):
        from shared_exit import refine_long_screen
        start = np.r_[np.zeros(7), .034, .034]
        end = np.r_[np.zeros(7), .0295, .0295]
        for n in (31, 32):
            coarse = np.linspace(start, end, n)
            fine = refine_long_screen(coarse, [7, 8], .032)
            np.testing.assert_array_equal(fine[np.isin(fine[:, 7], coarse[:, 7])], coarse)
            self.assertLessEqual(abs(np.diff(fine[:, 7])).max(), .0000100001)
            np.testing.assert_array_equal(fine[:, 7], fine[:, 8])
        with self.assertRaises(Rejected):
            refine_long_screen(coarse, [7, 8], .030)

        checker = self.checker
        checker.label, checker.jaws = "bottle", [7, 8]
        geometry = SimpleNamespace(to_transformation_matrix=lambda: np.eye(4))
        fk = SimpleNamespace(compute_forward_kinematics=Mock(),
                             get_link_pose=lambda _: SimpleNamespace(inv=lambda: geometry))
        checker.pp = SimpleNamespace(pinocchio_model=fk, move_group_link_id=0, robot=SimpleNamespace(
            set_qpos=lambda q, _: setattr(checker.world, "opening", q[7])))

        def hit(side, depth):
            return SimpleNamespace(link_name1="bottle", link_name2=side+"_gripper_finger_link",
                res=SimpleNamespace(get_contacts=lambda: [SimpleNamespace(penetration_depth=depth, pos=[0.,0.,0.])]))

        def contacts(_):
            q = checker.world.opening
            return [hit(side, width-q) for side,width in [('l', .03386), ('r', second)] if width >= q]

        checker.world.check_collision = contacts
        args = checker, np.eye(4), start, .032
        with patch.dict("sys.modules", {"mplib.collision_detection.fcl": SimpleNamespace(
                CollisionRequest=lambda **_kw: object())}):
            second = .03088
            with self.assertRaisesRegex(Rejected, "penetration"):
                SharedExitCheck.pad_contact(*args, max_jaw_step_m=.00015)
            result = SharedExitCheck.pad_contact(*args, max_jaw_step_m=.00015, long_screen=True)
            self.assertTrue(.03086 <= result["jaws_m"][0] <= second)
            self.assertEqual(len(result['checked_widths_m']),result['sampled_jaw_positions'])
            from full_shelf_recipe_close96 import verify_preclose_pads
            from audit_long_screen import check_grid, pad_trace
            checker.scene=SimpleNamespace(plan_from_slot=np.eye(4))
            fk.get_link_pose=lambda _:SimpleNamespace(inv=lambda:geometry,to_transformation_matrix=lambda:np.eye(4))
            checker.pad_contact=lambda *a,**kw:SharedExitCheck.pad_contact(checker,*a,**kw)
            pads=[]
            verify_preclose_pads(*args,step_m=.00015,diagnostics=pads,long_screen=True)
            self.assertEqual(len(pads),3)
            for p in pads:
                check_grid(p)
                self.assertAlmostEqual(pad_trace(p)['l_gripper_finger_link'],2.98)
                p['contact_samples'][-1]['palm_m'][2]=.027
                with self.assertRaises(ValueError):check_grid(p)
            for second in (.03083, 0.):
                with self.assertRaisesRegex(Rejected, "penetration"):
                    SharedExitCheck.pad_contact(*args, max_jaw_step_m=.00015, long_screen=True)
            with self.assertRaises(ValueError):
                SharedExitCheck.pad_contact(*args, jaw_path_m=[[.034]*2]*2, long_screen=True)

    def test_jaw_recenter_uses_signed_inner_pad_positions_not_tip_contacts(self):
        left = {"palm_m": [-.012, -.027, .016]}
        right = {"palm_m": [-.011, .0388, .010]}
        first = {"l_gripper_finger_link": left, "r_gripper_finger_link": right}
        self.assertAlmostEqual(pad_contact_center(first), .0059)
        right["palm_m"][2] = .027
        self.assertIsNone(pad_contact_center(first))

    def test_independent_jaws_replay_the_same_path_for_each_pose(self):
        checker = self.checker
        checker.jaws = [7, 8]
        path = [[.049, .049], [.04885, .049], [.04885, .04885]]

        def pad(_pose, q, _radius, **kw):
            if kw.get("seek_finger", "").startswith("l_"):
                return dict(jaw_path_m=path[:2], jaws_m=path[1])
            if kw.get("seek_finger", "").startswith("r_"):
                np.testing.assert_allclose(q[checker.jaws], path[1])
                return dict(jaw_path_m=path[1:], jaws_m=path[2])
            self.assertEqual(kw["jaw_path_m"], path)
            return dict(jaws_m=path[2])

        checker.pad_contact = Mock(side_effect=pad)
        terminal = np.r_[np.zeros(7), .049, .049]
        result = check_supported_jaws(checker, terminal, .03, self.variants, jaw_step_m=.00015, independent=True)
        self.assertEqual(result["jaw_path_m"], path)
        self.assertEqual(len(result["hypotheses"]), 3)
        self.assertEqual(checker.pad_contact.call_count, 5)

    def test_prescribed_path_cannot_skip_collision_samples(self):
        terminal = np.r_[np.zeros(7), .049, .049]
        checker = self.checker
        checker.jaws = [7, 8]
        fk = SimpleNamespace(compute_forward_kinematics=Mock(), get_link_pose=lambda _: SimpleNamespace(
            inv=lambda: SimpleNamespace(to_transformation_matrix=lambda: np.eye(4))))
        checker.pp = SimpleNamespace(pinocchio_model=fk, move_group_link_id=0)
        with patch.dict("sys.modules", {"mplib.collision_detection.fcl": SimpleNamespace(
                CollisionRequest=lambda **_kw: object())}):
            for path in ([[.049, .049], [.045, .0489]], [[.049, .049], [.0491, .049]]):
                with self.assertRaisesRegex(ValueError, "bounded, monotonic"):
                    SharedExitCheck.pad_contact(checker, np.eye(4), terminal, .03, jaw_path_m=path)


if __name__ == "__main__":
    unittest.main()
