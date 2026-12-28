import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from recovery import Rejected, color_ranked_component, color_signature, foreground, isolate, plan, register, run
from pregrasp_check import stretch
from radial_pose import DepthView
from carry_check import verify_sweep


def sample(shape):
    theta = np.linspace(0, 2*np.pi, 30, endpoint=False)
    rings = []
    if shape in {"bottle", "can"}:
        for z in np.linspace(.005,.182,28):
            r=.016 if shape=="bottle" and z>.137 else .029
            rings.append(np.column_stack((r*np.cos(theta),.047+r*np.sin(theta),np.full(len(theta),z))))
        return np.vstack(rings)
    for ix in range(3):
        other = [j for j in range(3) if j != ix]
        limits=[(-.026,.026),(.021,.073),(.004,.184)]
        a,b=np.meshgrid(*(np.linspace(*limits[j],14) for j in other))
        for x in limits[ix]:
            p=np.empty((a.size,3))
            p[:,ix],p[:,other[0]],p[:,other[1]]=x,a.ravel(),b.ravel()
            rings.append(p)
    return np.vstack(rings)


def tilted(kind):
    pre=sample(kind)
    r=Rotation.from_euler("xyz",[55,17,-11],degrees=True).as_matrix()
    center=(pre.min(0)+pre.max(0))/2
    post=(pre-center)@r.T+center+[.008,.005,.014]
    idx=np.argmax(pre[:,2]+.01*pre[:,0])
    return pre,post,r,[pre[idx],post[idx]]


class RecoveryTests(unittest.TestCase):
    def test_front_neighbor_selection_excludes_target_and_rear_from_color_and_depth(self):
        from relative_clearance import sprite_front_lane_pixels

        points = np.array([[.17, .07, .12], [.17, .07, .12], [.17, .20, .12], [.04, .07, .12]])
        colors = np.array([[16, 180, 50], [210, 10, 30], [16, 180, 50], [16, 180, 50]], dtype=np.uint8)
        np.testing.assert_equal(sprite_front_lane_pixels(points, colors, .008),
                                [True, False, False, False])

    def test_local_unload_ranks_a_short_move_that_improves_both_gaps(self):
        from local_righting import search_local_cola_unload

        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("y", 90., degrees=True).as_matrix()
        model = SimpleNamespace(z=np.array([0., .275]))
        scene = SimpleNamespace(contacts=lambda p: [])
        gate = lambda p: .0003 - .5 * p[1, 3]
        neighbor = lambda p: .0002 - .5 * p[0, 3]

        def connector(pose, previous):
            if np.linalg.norm(previous - pose[:3, 3]) > .001:
                return None, dict(status="step_too_large")
            return pose[:3, 3], dict(status="ok")

        report = search_local_cola_unload(scene, start, model, gate, neighbor, np.zeros(3), connector, keep=2)
        self.assertEqual(report["status"], "local_unload_candidates_found")
        self.assertEqual(len(report["candidates"]), 2)
        for candidate in report["candidates"]:
            self.assertGreaterEqual(candidate["nominal_gains_m"][0], 0.)
            self.assertGreaterEqual(candidate["nominal_gains_m"][1], .00012)
            self.assertLessEqual(np.linalg.norm(candidate["entry_arm_q"][-1]), .0033)

    def test_arm_escape_preserves_only_a_verified_partial_prefix_when_goal_is_unreachable(self):
        from local_righting import preview_translation_escape

        start = np.eye(4)
        scene = SimpleNamespace(contacts=lambda pose: [])
        gap = lambda p: min(.002, .0002 + p[2, 3] * .25)

        def connector(pose, previous):
            destination = pose[:3, 3]
            if destination[2] > .006:
                return None, dict(status="arm_barrier")
            return destination.copy(), dict(status="clear")

        report = preview_translation_escape(scene, start, gap, gap, limit=180,
                                            arm_step=connector, arm_start=np.zeros(3))
        self.assertEqual(report["status"], "no_arm_reachable_clearance_escape")
        self.assertNotIn("waypoints", report)
        prefix = report["best_verified_prefix"]
        q = np.array(prefix["entry_arm_q"])
        self.assertTrue(np.all(q[:, 2] <= .006))
        self.assertGreater(q[-1, 2], 0.)
        np.testing.assert_allclose(q, np.array(prefix["waypoints"])[:, :3, 3])

    def test_gate_departure_requires_clearance_evidence_in_addition_to_zero_impulse(self):
        from finger_support import CarriedDepartureGuard

        gate = "cola_gate_2"
        guard = CarriedDepartureGuard({gate: (.002, 0.)}, {gate}, witnesses_required=(gate,))
        for _ in range(4):
            self.assertIsNone(guard.check({}, {gate: False}))
        self.assertFalse(guard.report()["free_at_end"])
        self.assertIsNone(guard.check({gate: (.0019, 0.)}, {gate: False}))
        self.assertIn("intensified", guard.check({gate: (.0031, 0.)}, {gate: False}))
        for _ in range(3):
            self.assertIsNone(guard.check({}, {gate: True}))
        self.assertTrue(guard.report()["free_at_end"])
        self.assertIn("renewed", guard.check({gate: (.001, 0.)}, {gate: False}))

    def test_cola_launch_audit_rejects_a_gate_gap_reduction_even_without_collision(self):
        from probe_disturbance import verify_closed_launch_models

        def fk(q):
            state.matrix = np.eye(4)
            state.matrix[:3, 3] = q[:3]

        state = SimpleNamespace()
        model = SimpleNamespace(compute_forward_kinematics=fk, get_link_pose=lambda _: SimpleNamespace(
            to_transformation_matrix=lambda: state.matrix.copy()))
        checker = SimpleNamespace(pp=SimpleNamespace(pinocchio_model=model, move_group_link_id=0),
                                  indices=np.arange(7), start=np.zeros(7),
                                  scene=SimpleNamespace(plan_from_slot=np.eye(4)),
                                  place=lambda *a, **kw: None, world=object())
        prior = np.zeros(7)
        route = np.zeros((2, 7))
        route[1, 0] = .00005
        gate = lambda p: .00036 - p[0, 3]
        with patch("carry_check.contact_depths", return_value={}), patch("carry_check.verify_sweep", return_value=4):
            self.assertEqual(len(verify_closed_launch_models(checker, np.eye(4), route, route, prior,
                                                            lambda _: .0005)), 2)
            with self.assertRaisesRegex(Rejected, "reduce rear gate clearance"):
                verify_closed_launch_models(checker, np.eye(4), route, route, prior, lambda _: .0005, gate)
            route[1, 0] = -.00005
            rows = verify_closed_launch_models(checker, np.eye(4), route, route, prior, lambda _: .0005, gate)
            with self.assertRaisesRegex(Rejected, "lacks sustained neighbor clearance gain"):
                verify_closed_launch_models(checker, np.eye(4), route, route, prior, gate, gate,
                                            require_neighbor_gain=True)
            route[1, 0] = -.00015
            gained = verify_closed_launch_models(checker, np.eye(4), route, route, prior, gate, gate,
                                                 require_neighbor_gain=True, bound_payload_motion=True)
            route[1, 0] = -.004
            with self.assertRaisesRegex(Rejected, "exceeds 3.5 mm"):
                verify_closed_launch_models(checker, np.eye(4), route, route, prior, gate, gate,
                                            require_neighbor_gain=True, bound_payload_motion=True)
        self.assertTrue(all(r["min_gate_gap_m"] >= r["initial_gate_gap_m"] for r in rows))
        self.assertTrue(all(r["end_neighbor_gap_m"] - r["initial_neighbor_gap_m"] >= .00012 for r in gained))

    def test_retimed_launch_preserves_the_verified_joint_prefix_and_previous_command(self):
        from probe_disturbance import checked_hover_handoff, retimed_closed_launch

        base = np.zeros(7)
        previous = base + .001
        path = np.zeros((3, 7))
        path[:, 0] = [.002, .002, .009]
        path[:, 1] = [0., .002, .002]
        commanded, modeled, arc = retimed_closed_launch(path, previous, base)
        self.assertEqual(arc, .006)
        np.testing.assert_allclose(commanded[0], previous)
        np.testing.assert_allclose(modeled[-1, :2], [.004, .002])
        np.testing.assert_allclose(commanded - previous, modeled)
        self.assertTrue(np.all((modeled[:, 0] <= .002) | (modeled[:, 1] == .002)))
        checked_hover_handoff(commanded, previous, base, .05)
        with self.assertRaises(Rejected):
            retimed_closed_launch(np.zeros((3, 7)), previous, base)

    def test_cola_micro_departure_keeps_the_existing_actuator_command_at_start(self):
        from probe_disturbance import checked_hover_handoff, closed_delta_handoff

        prior = np.full(7, .004)
        measured = np.full(7, .005)
        goal = np.full(7, .007)
        commands, virtual = closed_delta_handoff(prior, measured, goal)
        np.testing.assert_allclose(commands[0], prior)
        np.testing.assert_allclose(commands[-1], prior + goal - measured)
        np.testing.assert_allclose(virtual[-1], goal)
        checked_hover_handoff(commands, prior, measured, .05)
        with self.assertRaises(Rejected):
            closed_delta_handoff(prior, measured, goal + .020)

    def test_cola_departure_guard_rejects_new_intensified_and_returning_contacts(self):
        from finger_support import CarriedDepartureGuard

        guard = CarriedDepartureGuard({"deck": (.012, .00002)}, {"deck", "rail"}, trace=True)
        self.assertIsNone(guard.check({"deck": (.010, .00004)}))
        self.assertIn("intensified", guard.check({"deck": (.010, .00015)}))
        self.assertIn("new or renewed", guard.check({"neighbor": (.001, 0.)}))
        for _ in range(3):
            self.assertIsNone(guard.check({}))
        self.assertTrue(guard.report()["free_at_end"])
        self.assertIn("renewed", guard.check({"deck": (.001, 0.)}))
        self.assertEqual(guard.report()["substep_contacts"][0], {"deck": (.010, .00004)})
        self.assertEqual(guard.report()["substep_contacts"][-1], {"deck": (.001, 0.)})
        invalid = CarriedDepartureGuard({"neighbor": (.001, 0.)}, {"deck"})
        self.assertEqual(invalid.unsupported, ["neighbor"])

    def test_closed_hover_handoff_checks_actual_position_and_last_command(self):
        from probe_disturbance import checked_hover_handoff

        previous = np.zeros(7)
        route = np.tile(np.array([0., .002, .006, .008, .008])[:, None], (1, 7))
        evidence = checked_hover_handoff(route, previous, previous, .05)
        self.assertLessEqual(evidence["peak_acceleration_rad_s2"], 2.5)
        with self.assertRaises(Rejected):
            checked_hover_handoff(route, np.full(7, .008), previous, .05)
        with self.assertRaises(Rejected):
            checked_hover_handoff(route, previous, np.full(7, .007), .05)

    def test_carried_edge_margin_detects_a_dip_between_clear_endpoints(self):
        from local_righting import carried_edge_min_gap

        start, finish = np.array([0.]), np.array([1.])
        calls = []

        def payload_at(q):
            calls.append(float(q[0]))
            return np.sin(np.pi * q[0])

        gap = lambda p: .0002 - .00012 * p
        minimum = carried_edge_min_gap(start, finish, payload_at, gap)
        np.testing.assert_allclose(calls, [0., .25, .5, .75, 1.])
        self.assertAlmostEqual(minimum, .00008)
        self.assertEqual(carried_edge_min_gap(start, finish, payload_at, lambda _: np.nan), -np.inf)

    def test_carry_timing_tries_another_law_after_collision_veto(self):
        from carry_check import smooth_carry_timing

        tried = []
        nodes = [[.02, .01], [.03, -.01], [.06, -.005]]
        start = np.zeros(2)

        def audit(path, method):
            tried.append(method)
            padded = np.vstack((start, start, path, path[-1:]))
            self.assertLessEqual(np.abs(np.diff(padded, axis=0)).max() / .05, .9)
            self.assertLessEqual(np.abs(np.diff(padded, n=2, axis=0)).max() / .05**2, 2.5)
            return method == "exact_polyline"

        checked = smooth_carry_timing(nodes, start, .05, 180, accept_path=audit)
        self.assertTrue(tried[0].startswith("cubic"))
        self.assertEqual(tried[-1], "exact_polyline")
        np.testing.assert_allclose(checked[-1], nodes[-1])

    def test_escape_rejects_blocked_arm_edges_but_keeps_a_reachable_detour(self):
        from local_righting import preview_translation_escape

        scene = SimpleNamespace(contacts=lambda p: [])
        start = np.eye(4)
        gate = lambda p: .0003 - p[1, 3]
        neighbor = lambda p: .0003 - p[0, 3]

        def connector(pose, previous):
            x, y, z = pose[:3, 3]
            if x < -.0009 and z < .0019:
                return None, dict(status="gripper_against_barrier", collisions=["guide"])
            np.testing.assert_array_less(np.abs(pose[:3, 3] - previous), [.0011] * 3)
            return pose[:3, 3].copy(), dict(status="clear")

        route = preview_translation_escape(scene, start, gate, neighbor, limit=1000,
                                           arm_step=connector, arm_start=np.zeros(3))
        self.assertEqual(route["status"], "coupled_escape_clearance_found")
        self.assertTrue(np.all(np.asarray(route["end_gaps_m"]) >= .003))
        self.assertGreater(route["arm_rejections"]["gripper_against_barrier"], 0)
        points = np.asarray(route["entry_arm_q"])
        self.assertGreaterEqual(points[points[:, 0] < -.0009, 2].min(), .0019)
        np.testing.assert_allclose(points, np.asarray(route["waypoints"])[:, :3, 3])

    def test_coupled_escape_can_open_a_gap_unavailable_to_translation(self):
        from local_righting import preview_translation_escape

        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("y", 90., degrees=True).as_matrix()
        start[:3, 3] = [-.10, 0., .10]
        scene = SimpleNamespace(contacts=lambda p: [])
        gate = lambda p: .001 + .12 * float(p[1, 2])
        neighbor = lambda p: .001 + .12 * float(p[2, 2])
        straight = preview_translation_escape(scene, start, gate, neighbor, limit=30)
        self.assertEqual(straight["status"], "no_clear_translation_escape")
        coupled = preview_translation_escape(scene, start, gate, neighbor, limit=300, payload_height=.20)
        self.assertEqual(coupled["status"], "coupled_escape_clearance_found")
        self.assertTrue(np.all(np.asarray(coupled["end_gaps_m"]) >= .003))
        pose = np.asarray(coupled["waypoints"][-1])
        np.testing.assert_allclose(pose[:3, 3] + .1 * pose[:3, 2],
                                   start[:3, 3] + .1 * start[:3, 2] + coupled["offset_slot_m"])
        clearance = preview_translation_escape(scene, start, gate, neighbor, limit=300, payload_height=.20,
                                               clearance_priority=True)
        self.assertEqual(clearance["status"], "coupled_escape_clearance_found")
        self.assertTrue(np.all(np.asarray(clearance["end_gaps_m"]) >= .003))

    def test_translation_escape_clears_two_obstacles_without_moving_them_or_turning(self):
        from local_righting import preview_translation_escape

        start = np.eye(4)
        scene = SimpleNamespace(contacts=lambda pose: [])
        gate = lambda p: .0002 - p[1, 3]
        neighbor = lambda p: .0003 - p[0, 3]
        route = preview_translation_escape(scene, start, gate, neighbor)
        self.assertEqual(route["status"], "translation_clearance_found")
        self.assertTrue(np.all(np.asarray(route["end_gaps_m"]) >= .003))
        path = np.array(route["waypoints"])
        np.testing.assert_allclose(path[:, :3, :3], np.broadcast_to(np.eye(3), path[:, :3, :3].shape))
        self.assertLess(path[-1, 0, 3], 0.)
        self.assertLess(path[-1, 1, 3], 0.)
        barrier = SimpleNamespace(contacts=lambda pose: [{"obstacle": "shelf"}] if pose[1, 3] < -.001 else [])
        blocked = preview_translation_escape(barrier, start, gate, neighbor, limit=60)
        self.assertEqual(blocked["status"], "no_clear_translation_escape")
        self.assertNotIn("waypoints", blocked)

    def test_opening_sweep_allows_only_disappearing_target_pad_contacts(self):
        from carry_check import FINGERS
        from local_righting import sweep_open_jaws

        q0 = np.array([.1, .2, .026, .028])
        pad = tuple(sorted(("can", FINGERS[0])))
        world = SimpleNamespace(q=q0.copy(), set_qpos_all=lambda q: None)

        def enter(payload, q, *, attach):
            self.assertFalse(attach)
            world.q = q.copy()

        def update(q, update_kinematics):
            np.testing.assert_equal(q[:2], q0[:2])
            world.q = q.copy()

        checker = SimpleNamespace(label="can", jaws=[2, 3], indices=[0, 1], world=world,
                                  place=enter, pp=SimpleNamespace(robot=SimpleNamespace(set_qpos=update)))
        with patch("carry_check.contact_depths",
                   side_effect=lambda w: {pad: max(.0, .030 - w.q[2]) / 4.} if w.q[2] < .030 else {}):
            opened = sweep_open_jaws(checker, np.eye(4), q0)
        self.assertEqual(opened["status"], "opening_clear")
        np.testing.assert_allclose(world.q[2:], [.045, .045])
        np.testing.assert_allclose(q0[2:], [.026, .028])
        with patch("carry_check.contact_depths", side_effect=lambda w: {} if w.q[3] < .035
                   else {("guide", FINGERS[1]): .0001}):
            blocked = sweep_open_jaws(checker, np.eye(4), q0)
        self.assertEqual(blocked["status"], "opening_contact_rejected")

    def test_rim_landing_brackets_dock_and_limits_lean(self):
        from local_righting import rim_contact_band, rim_landing_hover

        model = SimpleNamespace(z=np.array([0., .12]), radius=np.array([.03, .032]))
        def contacts(pose):
            rim = pose[2, 3] - model.radius[0] * np.linalg.norm(pose[2, :2])
            return [] if rim >= 0. else [dict(obstacle="feed_level_dock_1", depth_m=-rim)]

        scene = SimpleNamespace(contacts=contacts)
        attitude = Rotation.identity()
        landing = [0., .038, .002]
        pose = rim_landing_hover(scene, model, landing, attitude, (10., 180.))
        self.assertIsNotNone(pose)
        self.assertFalse(contacts(pose))
        self.assertAlmostEqual(np.rad2deg(np.arccos(pose[2, 2])), 10.)
        self.assertLess(abs(pose[0, 3]), .001)
        self.assertEqual(pose[1, 3], .038)
        blocked = SimpleNamespace(contacts=lambda p: contacts(p) + [{"obstacle": "neighbor", "depth_m": .001}])
        self.assertIsNone(rim_landing_hover(blocked, model, landing, attitude, (10., 180.)))
        with self.assertRaises(ValueError):
            rim_landing_hover(scene, model, landing, attitude, (15., 180.))
        narrow = SimpleNamespace(z=model.z, radius=np.array([.021, .032]))
        with self.assertRaises(ValueError):
            rim_landing_hover(scene, narrow, landing, attitude, (10., 180.))
        beveled = SimpleNamespace(z=np.array([0., .0018, .004, .12]),
                                  radius=np.array([.00056, .028, .032, .032]))
        self.assertEqual(rim_contact_band(beveled, 0.)[:2], (.00056, 0.))
        radius, height, margin = rim_contact_band(beveled, 10.)
        self.assertEqual((radius, height), (.028, .0018))
        self.assertGreater(margin, .003)

    def test_upper_grasp_specs_follow_visual_tip_not_unsigned_axis(self):
        from shared_exit import upper_can_grasp_specs

        center = np.array([.03, .07, .04])
        axis = np.array([1., 0., 0.])
        for visual_sign in (1., -1.):
            track = dict(status="signed_axis_tracked",
                         final=dict(center=center.tolist(), signed_axis=(visual_sign * axis).tolist()))
            specs, sign = upper_can_grasp_specs(center, axis, track)
            self.assertEqual(sign, visual_sign)
            self.assertEqual(len(specs), 24)
            self.assertEqual(sorted({sign * offset for _, offset, _ in specs}), [.003, .008, .014, .020])
            inboard, _ = upper_can_grasp_specs(center, axis, track, palm_inboard=True)
            self.assertEqual(len(inboard), 18)
            self.assertTrue(all(sign * lean >= 42. and sign * offset > 0. for lean, offset, _ in inboard))
        track["final"]["signed_axis"] = [0., 1., 0.]
        with self.assertRaises(Rejected):
            upper_can_grasp_specs(center, axis, track)

    def test_release_oriented_grip_keeps_signed_target_across_entry_routes(self):
        from shared_exit import release_oriented_grasps

        origin = np.zeros(3)
        axis = np.array([1., 0., 0.])
        height = .12
        points = np.c_[np.linspace(0., height, 160), np.zeros((160, 2))]
        model = SimpleNamespace(radius=np.array([.030, .032]))
        for sign in (-1., 1.):
            candidates = list(release_oriented_grasps(origin, axis, model, height, points, sign))
            self.assertEqual(len(candidates), 24)
            for candidate in candidates:
                self.assertAlmostEqual(sign*candidate["offset_m"], .017)
                self.assertIn(candidate["release_jaw_center_shift_m"], (.0015, .002))
                self.assertTrue(candidate["via_xyz"])

    def test_nearby_physical_landings_require_full_dock_footprint_and_no_neighbor(self):
        from local_righting import nearby_dock_landings

        def contacts(pose):
            x, _, z = pose[:3, 3]
            result = []
            if x < -.001:
                result.append(dict(obstacle="neighbor", depth_m=.001))
            if z < 0.:
                result.append(dict(obstacle="feed_level_dock_1", depth_m=-z))
            return result

        model = SimpleNamespace(radius=np.array([.025, .032]))
        scene = SimpleNamespace(contacts=contacts)
        fixtures = [dict(name="feed_level_dock_1", boxes=[
            dict(center=[0., .042, -.005], basis=np.eye(3).tolist(), half=[.039, .041, .005])])]
        candidates = nearby_dock_landings(scene, model, fixtures, [0., .034])
        self.assertTrue(candidates)
        np.testing.assert_allclose(candidates[0]["offset_from_original_m"], [0., 0.], atol=1e-9)
        points = np.array([row["xyz_slot_m"] for row in candidates])
        self.assertTrue(np.all((points[:, 0] >= -.001) & (points[:, 0] <= .012 + 1e-9)))
        self.assertTrue(np.all(np.abs(points[:, 1] - .042) <= .014 + 1e-9))
        self.assertTrue(np.any(points[:, 0] > .002))
        self.assertTrue(np.any(points[:, 1] > .034))
        self.assertEqual(nearby_dock_landings(SimpleNamespace(contacts=lambda p: []),
                                               model, fixtures, [0., .034]), [])

    def test_landing_search_uses_only_measured_lateral_band_and_original_depth(self):
        from local_righting import inspect_righting

        scene = SimpleNamespace(contacts=lambda pose: [])
        model = SimpleNamespace(z=np.array([0., .12]), radius=np.array([.03]))
        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 105., degrees=True).as_matrix()
        start[:3, 3] = [.04, .10, .06]
        args = (scene, model, start, (-.002, .002))
        for x in (-.002, 0., .002):
            route = inspect_righting(*args, .038, landing_x=x)
            self.assertEqual(route["status"], "geometry_path_found")
            np.testing.assert_allclose(route["upright_bottom_slot_m"], [x, .038, .002])
        with self.assertRaises(ValueError):
            inspect_righting(*args, .038, landing_x=.0021)
        for depth in (None, .1, np.nan):
            result = inspect_righting(*args, depth, landing_x=0.)
            self.assertEqual(result["status"], "original_landing_depth_unverified")
            self.assertNotIn("waypoints", result)

    def test_return_reorientation_keeps_can_upright_and_in_same_landing(self):
        from local_righting import check_route

        scene = SimpleNamespace(contacts=lambda pose: [])
        model = SimpleNamespace(z=np.array([0., .12]), radius=np.array([.03]))
        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 105., degrees=True).as_matrix()
        start[:3, 3] = [.04, .10, .06]
        args = (scene, start, model, (0., .04), (.01, -.04), .07, 0., (0., 0., .006))
        common = dict(aisle_first=True, egress_yaw=14., return_lift=.065)
        baseline = check_route(*args, **common)
        turned = check_route(*args, **common, return_yaw=-30.)
        self.assertEqual(turned["status"], "geometry_path_found")
        poses = {w["phase"]: np.asarray(w["payload_pose_slot"]) for w in turned["waypoints"]}
        self.assertEqual(list(poses)[-4:],
                         ["upright_return_lift", "upright_return_reorient", "upright_transfer", "upright_hover"])
        lift, reorient, terminal = (poses[k] for k in
                                    ("upright_return_lift", "upright_return_reorient", "upright_hover"))
        np.testing.assert_allclose(lift[:3, 3], reorient[:3, 3], atol=1e-9)
        np.testing.assert_allclose(terminal[:3, 2], [0., 0., 1.], atol=1e-9)
        np.testing.assert_allclose(terminal[:3, 3], baseline["upright_bottom_slot_m"])
        angle = Rotation.from_matrix(reorient[:3, :3] @ lift[:3, :3].T).as_rotvec(degrees=True)
        np.testing.assert_allclose(angle, [0., 0., -30.], atol=1e-9)
        with self.assertRaises(ValueError):
            check_route(*args, aisle_first=True, return_yaw=15.)

    def test_upright_return_crosses_high_without_changing_the_landing(self):
        from local_righting import check_route

        scene = SimpleNamespace(contacts=lambda pose: [])
        model = SimpleNamespace(z=np.array([0., .12]), radius=np.array([.03]))
        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 105., degrees=True).as_matrix()
        start[:3, 3] = [.04, .10, .06]
        args = (scene, start, model, (0., .04), (.01, -.04), .07, 0., (0., 0., .006))
        old = check_route(*args, aisle_first=True, egress_yaw=14.)
        high = check_route(*args, aisle_first=True, egress_yaw=14., return_lift=.065)
        self.assertEqual(high["status"], "geometry_path_found")
        self.assertEqual([w["phase"] for w in high["waypoints"]][-4:],
                         ["righting_rotation", "upright_return_lift", "upright_transfer", "upright_hover"])
        a, b, c, d = np.array([w["payload_pose_slot"] for w in high["waypoints"][-4:]])[:, :3, 3]
        np.testing.assert_allclose(b - a, [0., 0., .065], atol=1e-9)
        self.assertAlmostEqual(b[2], c[2])
        np.testing.assert_allclose(c[:2], d[:2])
        np.testing.assert_allclose(d, old["upright_bottom_slot_m"])
        with self.assertRaises(ValueError):
            check_route(*args, aisle_first=True, return_lift=.12)

    def test_aisle_upright_preview_has_no_unverified_dock_return(self):
        from local_righting import check_route

        model = SimpleNamespace(z=np.array([0., .12]), radius=np.array([.03]))
        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 100., degrees=True).as_matrix()
        start[:3, 3] = [.04, .11, .06]
        scene = SimpleNamespace(contacts=lambda p: [])
        args = (scene, start, model, (0., .04), (.01, -.04), .05, 0., (0., 0., .006))
        route = check_route(*args, aisle_first=True, egress_yaw=14., aisle_upright_only=True)
        self.assertEqual(route["status"], "geometry_path_found")
        self.assertIsNone(route["upright_bottom_slot_m"])
        self.assertEqual(route["waypoints"][-1]["phase"], "righting_rotation")
        np.testing.assert_allclose(np.asarray(route["waypoints"][-1]["payload_pose_slot"])[:3, 2],
                                   [0., 0., 1.], atol=1e-9)
        far = check_route(*args, aisle_first=True, egress_yaw=14., aisle_upright_only=True,
                          egress_shoulder=(.56, .64, .40))
        a, b = [np.asarray(t["waypoints"][2]["payload_pose_slot"]) for t in (route, far)]
        self.assertLess((b[:3, 3] + .06*b[:3, 2])[1], (a[:3, 3] + .06*a[:3, 2])[1])
        self.assertLess(Rotation.from_matrix(b[:3, :3] @ start[:3, :3].T).magnitude(),
                        Rotation.from_matrix(a[:3, :3] @ start[:3, :3].T).magnitude())
        with self.assertRaises(ValueError):
            check_route(*args, aisle_upright_only=True)

    def test_cap_depth_mask_requires_a_nearby_end_facing_ray(self):
        from metric_depth_refit import cap_depth_ray_mask

        points = np.array([[0., 0., .114], [.025, 0., .114], [0., 0., .090], [.010, 0., .116]])
        p = np.eye(4)
        np.testing.assert_array_equal(cap_depth_ray_mask(points, p, np.array([0., 0., .25]), .031, .114),
                                      [True, False, False, True])
        self.assertFalse(cap_depth_ray_mask(points, p, np.array([.3, 0., .115]), .031, .114).any())

    def test_lateral_relief_requires_stock_clearance_across_visual_poses(self):
        from unittest.mock import patch
        from local_righting import lateral_neighbor_reliefs

        s = SimpleNamespace(contacts=lambda pose: [{"obstacle": "fixture", "depth_m": .001}]
                            if pose[0, 3] < -.007 else [])
        poses = [np.eye(4), np.eye(4)]
        poses[1][0, 3] = -.0005
        with patch("local_righting.mesh_clearance", return_value=lambda pose: .005-pose[0, 3]):
            result = lateral_neighbor_reliefs(s, poses, "neighbor")
        self.assertEqual(result["status"], "lateral_reliefs_found")
        self.assertAlmostEqual(result["choices"][0]["offset_slot_m"][0], -.006)
        self.assertTrue(all(-.006 <= row["offset_slot_m"][0] < 0. for row in result["choices"]))

    def test_dock_return_requires_a_visually_upright_start(self):
        from local_righting import preview_upright_dock_return

        p = np.eye(4)
        p[:3,:3] = Rotation.from_euler("y", 12., degrees=True).as_matrix()
        with self.assertRaisesRegex(ValueError, "confirmed upright"):
            preview_upright_dock_return(None,None,[("image",p)]*3,[0.,.04],None)

    def test_righting_bank_rejects_fitted_mesh_pose_that_disagrees_with_its_axis(self):
        from local_righting import preview_free_righting_bank

        fit = dict(name="view", center_slot_m=[0.,0.,.06], signed_axis_slot=[1.,0.,0.], pose_slot=np.eye(4).tolist())
        model = SimpleNamespace(z=np.array([0., .12]))
        report = preview_free_righting_bank(None,model,dict(retained_hypotheses=[fit]*3),None,None,None)
        self.assertEqual(report["status"], "verified_mesh_poses_inconsistent")

    def test_lift_first_rejects_lateral_when_guide_clearance_stays_small(self):
        from unittest.mock import patch
        from local_righting import preview_lift_before_relief

        scene = SimpleNamespace(obstacles=[("Grape", None), ("cola_guide_right_dock_174", None)],
                                contacts=lambda _: [])
        checker = SimpleNamespace(scene=scene)
        def distance(_, names):
            return (lambda pose: .001) if names == {"cola_guide_right_dock_174"} else (lambda pose: .005-pose[0,3])
        with patch("local_righting.mesh_clearance", side_effect=distance):
            report = preview_lift_before_relief(checker, None, [("nominal", np.eye(4))], None, "Grape")
        self.assertEqual(report["status"], "no_lift_first_relief")
        self.assertTrue(all(r["failed_stage"] == "prelift" for r in report["trials"]))

    def test_coupled_egress_turns_and_translates_before_full_lift(self):
        from local_righting import check_route

        model = SimpleNamespace(z=np.array([0., .12]), radius=np.array([.03]))
        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 105., degrees=True).as_matrix()
        start[:3, 3] = [.04, .11, .06]
        motions = []
        scene = SimpleNamespace(contacts=lambda pose: (motions.append(pose.copy()), [])[1])
        args = (scene, start, model, (0., .04), (.01, -.02), .07, 0., (0., 0., .006))
        straight = check_route(*args, aisle_first=True)
        motions.clear()
        coupled = check_route(*args, aisle_first=True, egress_yaw=24.)
        self.assertEqual(coupled["status"], "geometry_path_found")
        self.assertEqual(coupled["waypoints"][2]["phase"], "angle_into_aisle")
        waypoints = np.array([step["payload_pose_slot"] for step in coupled["waypoints"]])
        centers = waypoints[:, :3, 3] + .06 * waypoints[:, :3, 2]
        self.assertTrue(np.all(np.diff(centers[1:4, 1]) < 0.))
        np.testing.assert_allclose(centers[1:4, 2], centers[1, 2])
        yaw = Rotation.from_matrix(waypoints[3, :3, :3] @ start[:3, :3].T).as_rotvec(degrees=True)
        np.testing.assert_allclose(yaw, [0., 0., 24.], atol=1e-9)
        np.testing.assert_allclose(waypoints[-1], straight["waypoints"][-1]["payload_pose_slot"])
        intermediate = next(p for p in motions if 7. < Rotation.from_matrix(
            p[:3, :3] @ start[:3, :3].T).as_rotvec(degrees=True)[2] < 15.)
        scene.contacts = lambda p: [{"obstacle": "neighbor", "depth_m": .001}] if np.allclose(
            p, intermediate, atol=1e-9) else []
        blocked = check_route(*args, aisle_first=True, egress_yaw=24.)
        self.assertEqual((blocked["status"], blocked["failed_phase"]), ("payload_collision", "angle_into_aisle"))
        with self.assertRaises(ValueError):
            check_route(*args, egress_yaw=24.)

    def test_free_turn_can_exit_to_aisle_before_lifting(self):
        from local_righting import check_route, inspect_righting

        scene = SimpleNamespace(contacts=lambda pose: [])
        model = SimpleNamespace(z=np.array([0., .12]), radius=np.array([.03]))
        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 105., degrees=True).as_matrix()
        start[:3, 3] = [.04, .08, .06]
        shift = (0., -.03, .025)
        plain = inspect_righting(scene, model, start, (-.002, .002), .04, turn_site_shift=shift)
        route = inspect_righting(scene, model, start, (-.002, .002), .04, turn_site_shift=shift,
                                 aisle_first=True)
        self.assertEqual(route["status"], "geometry_path_found")
        phases = [row["phase"] for row in route["waypoints"]]
        self.assertEqual(phases[1:6], ["near_lane_lift", "near_lane_alignment", "exit_to_aisle",
                                      "lift_for_turn", "righting_rotation"])
        points = np.array([row["payload_pose_slot"] for row in route["waypoints"]])[:, :3, 3]
        np.testing.assert_allclose(points[1, 1:], points[2, 1:])
        np.testing.assert_allclose(points[2, [0, 2]], points[3, [0, 2]])
        self.assertLess(points[3, 1], points[2, 1])
        self.assertGreater(points[4, 2], points[3, 2])
        np.testing.assert_allclose(plain["upright_bottom_slot_m"], route["upright_bottom_slot_m"])
        inward = check_route(scene, start, model, (0., .04), (.025, .09), .05, 0., (0., 0., .006),
                             aisle_first=True)
        self.assertEqual(inward["status"], "turn_site_not_toward_aisle")

    def test_free_turn_site_can_move_outward_and_up_without_moving_the_landing(self):
        from local_righting import inspect_righting

        scene = SimpleNamespace(contacts=lambda pose: [])
        model = SimpleNamespace(z=np.array([0., .12]), radius=np.array([.03]))
        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 105., degrees=True).as_matrix()
        start[:3, 3] = [.04, .08, .06]
        plain = inspect_righting(scene, model, start, (-.002, .002), .04)
        shifted = inspect_righting(scene, model, start, (-.002, .002), .04, turn_site_shift=(0., -.03, .025))
        np.testing.assert_allclose(plain["upright_bottom_slot_m"], shifted["upright_bottom_slot_m"])
        turn_xyz = [np.array(r["waypoints"][3]["payload_pose_slot"])[:3, 3] for r in (plain, shifted)]
        np.testing.assert_allclose(turn_xyz[1] - turn_xyz[0], [0., -.03, .025], atol=1e-9)

    def test_free_hold_depth_rejects_unobserved_or_slipping_grip(self):
        from free_hold_pose_bank import wrist_relative_evidence

        x, y = np.meshgrid(np.linspace(-.02, .02, 5), np.linspace(-.02, .02, 5))
        source = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        wrist = np.eye(4)
        wrist[:3, 3] = [.001, .002, -.001]
        dest = source + wrist[:3, 3]
        self.assertEqual(wrist_relative_evidence(source, dest, wrist)["status"], "attachment_depth_consistent")
        self.assertEqual(wrist_relative_evidence(source, dest + [0., 0., .004], wrist)["status"],
                         "attachment_depth_unresolved")
        self.assertEqual(wrist_relative_evidence(source[:8], dest[:8], wrist)["status"],
                         "attachment_support_insufficient")

    def test_guide_exit_requires_stable_clearance_and_rejects_recontact(self):
        from finger_support import GuideContactGuard

        guide = "cola_guide_right_dock"
        guard = GuideContactGuard(guide, {guide: .02}, exit_mode=True)
        for _ in range(19):
            self.assertIsNone(guard.check({}))
        self.assertTrue(guard.report()["guide_released"])
        self.assertFalse(guard.report()["free_hold_verified"])
        self.assertIsNone(guard.check({}))
        self.assertTrue(guard.report()["free_hold_verified"])
        self.assertIn("recontacted", guard.check({guide: .001}))
        self.assertFalse(guard.report()["free_hold_verified"])

    def test_grip_motion_audit_preserves_rotational_lever_and_separates_slip(self):
        from grip_motion_audit import motion_terms

        before = np.eye(4)
        after = np.eye(4)
        after[:3, :3] = Rotation.from_euler("y", 90., degrees=True).as_matrix()
        after[2, 3] = .002
        origin = np.array([.03, 0., 0.])
        target = np.array([-.03, 0., -.031])
        terms = motion_terms(before, after, np.eye(4), origin, target)
        np.testing.assert_allclose(terms["rigid_transport_slot_m"], [-.03, 0., -.028])
        np.testing.assert_allclose(terms["payload_slip_relative_to_wrist_slot_m"], [0., 0., -.003], atol=1e-10)

    def test_unloaded_turn_refuses_to_reuse_a_route_without_a_new_three_degree_candidate(self):
        from local_righting import preview_unloaded_turn

        checker = SimpleNamespace(start=np.zeros(7), indices=np.arange(7))
        with patch("local_righting.check_attached_righting") as arm:
            result = preview_unloaded_turn(checker, None, [("new_view", np.eye(4))],
                                           {"trials": [{"samples": [{"angle_deg": 6.}]}]}, np.zeros(7))
        self.assertEqual(result["status"], "unloaded_turn_not_verified")
        arm.assert_not_called()

    def test_guide_unload_rejects_persistent_nominal_overlap_before_arm_motion(self):
        from local_righting import preview_guide_unload

        scene = SimpleNamespace(contacts=lambda p: [dict(obstacle="guide", depth_m=.0002)])
        checker = SimpleNamespace(scene=scene, start=np.zeros(7), indices=np.arange(7))
        hypotheses = [("visual", np.eye(4))]
        with patch("local_righting.check_attached_righting") as arm:
            preview = preview_guide_unload(checker, None, hypotheses, "guide",
                                           [0., 0., 0.], [0., 0., 1.], np.zeros(7))
        self.assertEqual(preview["status"], "no_verified_guide_unload")
        arm.assert_not_called()

    def test_supported_turn_handoff_preserves_last_command_and_nominal_endpoint(self):
        from local_righting import continuous_turn_commands

        measured = np.zeros(7)
        previous = np.full(7, .0014)
        nominal = np.linspace(np.zeros(7), np.full(7, .004), 12)
        commands, audit = continuous_turn_commands(previous, measured, nominal, .05)
        np.testing.assert_array_equal(commands[0], previous)
        np.testing.assert_array_equal(commands[-1], nominal[-1])
        self.assertLess(audit["peak_acceleration_rad_s2"], 2.5)
        with self.assertRaises(Rejected):
            continuous_turn_commands(np.full(7, .01), measured, nominal, .05)

    def test_supported_turn_guard_rejects_overload_support_loss_and_new_contacts(self):
        from finger_support import GuideContactGuard

        guide = "cola_guide_right_dock"
        unarmed = GuideContactGuard(guide, {guide: .02, "other": .001})
        self.assertIsNone(unarmed.limit)
        guarded = GuideContactGuard(guide, {guide: .02})
        self.assertIsNone(guarded.check({guide: .024}))
        self.assertIn("exceeded", guarded.check({guide: .026}))
        self.assertIn("new payload contact", guarded.check({guide: .02, "grape": .001}))
        self.assertIsNone(guarded.check({}))
        self.assertIsNone(guarded.check({}))
        self.assertIn("support lost", guarded.check({}))
        self.assertFalse(guarded.report()["support_present_at_end"])
        self.assertAlmostEqual(guarded.report()["impulse_limit_ns"], .025)
        self.assertEqual([r["guide_impulse_ns"] for r in guarded.report()["physics_trace"]],
                         [.024, .026, .02, 0., 0., 0.])

    def test_same_supported_joint_turn_rejects_one_payload_start_without_refitting(self):
        from local_righting import audit_supported_turn_variants

        poses = [np.eye(4), np.eye(4)]
        poses[1][0, 3] = .003
        scene = SimpleNamespace(contacts=lambda p: ([dict(obstacle="grape", depth_m=.0002)]
                                                    if p[0, 3] else []))
        checker = SimpleNamespace(start=np.zeros(7), indices=np.arange(7), scene=scene, label="target",
                                  place=lambda *args, **kwargs: None, world=object())
        model = SimpleNamespace(residual=lambda x: np.zeros(len(x)))
        path = np.ones((2, 7)) * .001
        with patch("carry_check.contact_depths", return_value={}), patch("carry_check.verify_sweep", return_value=4) as sweep:
            result = audit_supported_turn_variants(checker, model, path, list(zip(("a", "b"), poses)),
                                                  "guide", [0., 0., 0.])
        self.assertEqual(result["status"], "same_turn_not_robust")
        self.assertEqual(result["hypotheses"][1]["status"], "payload_starts_in_non_support_contact")
        self.assertEqual(sweep.call_count, 1)
        np.testing.assert_array_equal(sweep.call_args.args[2], path)

    def test_supported_step_requires_complete_sequence_and_agreeing_endpoint(self):
        from closure_tracking import audit_supported_step_track

        endpoint = dict(center_slot_m=[0., 0., .1], signed_axis_slot=[0., 0., 1.])
        samples = [dict(tick=i) for i in range(9)]
        missing = audit_supported_step_track(None, None, None, endpoint, [], samples[:-1], 8)
        self.assertEqual(missing["status"], "post_step_pose_unresolved")
        checked = dict(endpoint, status="held_endpoint_cross_checked", shift_from_incremental_m=.001,
                       angle_from_incremental_deg=6.)
        with patch("closure_tracking.audit_closure_track", return_value={"status": "closure_axis_tracked"}), \
                patch("closure_tracking.audit_held_endpoint", return_value=checked):
            result = audit_supported_step_track(None, None, None, endpoint, [], samples, 8)
            self.assertEqual(result["status"], "post_step_pose_unresolved")
            checked["angle_from_incremental_deg"] = 2.
            result = audit_supported_step_track(None, None, None, endpoint, [], samples, 8)
        self.assertEqual(result["status"], "post_step_pose_cross_checked")
        self.assertFalse(result["motion_authorized"])

    def test_guide_turn_requires_an_observed_support_patch_and_rejects_new_contact(self):
        from finger_support import guide_turn_prefix

        guide = [dict(name="cola_guide_right_dock_1", boxes=[
            dict(basis=np.eye(3), half=[.01, .1, .01], center=[0., 0., -.01])])]
        model = SimpleNamespace(z=[0., .12], radius=[.03], support_points=lambda n: np.zeros((1, 3)))
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("y", 105., degrees=True).as_matrix()
        scene = SimpleNamespace(contacts=lambda p: [])
        accepted = guide_turn_prefix(scene, pose, model, guide)
        self.assertEqual(accepted["trials"][0]["status"], "nominal_supported_turn_prefix")
        self.assertFalse(accepted["motion_authorized"])
        offset = np.array([-.0008, 0., .0008])
        translated = guide_turn_prefix(scene, pose, model, guide, relief_slot_m=offset)
        base, moved = (np.asarray(r["trials"][0]["samples"][5]["pose_slot"]) for r in (accepted, translated))
        np.testing.assert_allclose(moved[:3, 3] - base[:3, 3], offset, atol=1e-9)
        with self.assertRaises(ValueError):
            guide_turn_prefix(scene, pose, model, guide, relief_slot_m=[.001, 0., 0.])
        outboard = np.array([.0004, 0., .0012])
        moved = guide_turn_prefix(scene, pose, model, guide, relief_slot_m=outboard, allow_outboard_relief=True)
        np.testing.assert_allclose(moved["relief_slot_m"], outboard)
        lead = guide_turn_prefix(scene, pose, model, guide, prelift_m=.0025)["trials"][0]
        np.testing.assert_allclose(np.asarray(lead["lead_pose_slot"])[:3, :3], pose[:3, :3])
        np.testing.assert_allclose(np.asarray(lead["lead_pose_slot"])[:3, 3] - pose[:3, 3], [0., 0., .0025])
        with self.assertRaises(ValueError):
            guide_turn_prefix(scene, pose, model, guide, relief_slot_m=[.001, 0., 0.], allow_outboard_relief=True)
        scene.contacts = lambda p: [dict(obstacle="grape", depth_m=.0001)] if p[2, 2] > pose[2, 2] else []
        self.assertEqual(guide_turn_prefix(scene, pose, model, guide)["trials"][0]["status"],
                         "turn_prefix_blocked")
        pose[2, 3] = .01
        self.assertEqual(guide_turn_prefix(SimpleNamespace(contacts=lambda p: []), pose, model, guide)
                         ["trials"][0]["status"], "no_visually_supported_pivot")

    def test_separating_step_rejects_deepening_new_and_late_contacts(self):
        from local_righting import check_separating_step

        def check(contact, **kwargs):
            scene = SimpleNamespace(contacts=lambda p: contact(float(p[2, 3])))
            return check_separating_step(scene, np.eye(4), np.array([0., 0., .006]), "grape", **kwargs)

        contact = lambda depth: [{"obstacle": "grape", "depth_m": depth}]
        clear = check(lambda z: contact(.0003 - z / 4.) if z < .001 else [])
        self.assertEqual(clear["status"], "payload_step_clear")
        self.assertLess(clear["neighbor_cleared_after_m"], .003)
        deeper = check(lambda z: contact(.0003 + .1 * z))
        self.assertEqual(deeper["checked_step"], 1)
        persistent = check(lambda z: contact(.0003))
        self.assertEqual(persistent["checked_step"], 6)
        self.assertEqual(check(lambda z: contact(.0002) if z else [])["status"], "separating_step_rejected")
        self.assertEqual(check(lambda z: contact(.0006))["status"], "initial_overlap_rejected")
        near_uncertain = check(lambda z: contact(.0012 - z / 2.) if z < .002 else [],
                               overlap_bound_m=.0015)
        self.assertEqual(near_uncertain["status"], "payload_step_clear")
        self.assertEqual(check(lambda z: contact(.0012 + .1 * z), overlap_bound_m=.0015)["checked_step"], 1)
        self.assertEqual(check(lambda z: contact(.0012), overlap_bound_m=.0015)["checked_step"], 6)

    def test_neighbor_closure_tracking_refuses_missing_depth_matches(self):
        from held_neighbor_depth import track_neighbor

        empty = np.empty((0, 3))
        seed = dict(center_slot_m=[0., 0., .06], up_slot=[0., 0., 1.])
        camera = {f"wrist_{key}": None for key in ("depth_m", "rgb", "intrinsic_cv", "world_from_camera_cv")}
        with patch("held_neighbor_depth.match_pair", return_value=(empty, empty, {"matched": 0})) as match:
            evidence = track_neighbor(camera, camera, np.eye(4), None, seed, np.zeros(13))
        self.assertEqual(match.call_count, 1)
        self.assertEqual(evidence["status"], "tracking_stopped")
        self.assertFalse(evidence["motion_authorized"])
        evidence = track_neighbor(camera, {}, np.eye(4), None, seed, np.zeros(13))
        self.assertEqual(evidence["reason"], "no common recorded RGB-D camera")

    def test_projected_coverage_separates_clipping_from_depth_occlusion(self):
        from held_neighbor_depth import projected_coverage

        sensors = dict(head_depth_m=np.array([[.8, 1.], [1., 2.]]), head_intrinsic_cv=np.eye(3),
                       head_world_from_camera_cv=np.eye(4))
        model = np.array([[.4, .4, 1.], [.2, .2, 1.2], [1.2, .3, 1.], [3., 0., 1.]])
        evidence = projected_coverage(model, sensors, "head", np.eye(4))
        self.assertEqual(evidence["nearer_surface_10mm"], 1)
        self.assertEqual(evidence["matching_depth_10mm"], 1)
        self.assertEqual(evidence["clipped_sample_count"], 1)
        self.assertEqual(evidence["projected_pixels"], 2)

    def test_head_archive_rejects_same_scene_with_different_closed_capture(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from held_neighbor_depth import verified_head_frames

        d = dict(case="CherrySodaCan", impulse="can_side_tip", station={"trace_sha256": "same"})
        s = dict(d, shared_close_trial={"held_head_scan": {
            "status": "head_scan_verified", "scans": ["shared_held_head_1.npz"]}})
        with TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / suffix for suffix in ("reference", "scan"))
            a.mkdir()
            b.mkdir()
            (a / "shared_closed_rgbd.npz").write_bytes(b"first")
            (b / "shared_closed_rgbd.npz").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "does not match"):
                verified_head_frames(a, b, d, s)
            (b / "shared_closed_rgbd.npz").write_bytes(b"first")
            self.assertEqual(verified_head_frames(a, b, d, s), [b / "shared_held_head_1.npz"])

    def test_neighbor_projection_is_signed_and_includes_tilted_can_length(self):
        from held_neighbor_depth import plane_gap
        from radial_pose import RadialProfile

        model = RadialProfile(np.array([0., .12]), np.array([.03, .03]))
        a = dict(center_slot_m=[0., 0., .06], up_slot=[0., 0., 1.])
        b = dict(center_slot_m=[.065, 0., .06], up_slot=[0., 0., 1.])
        normal = np.array([1., 0., 0.])
        self.assertAlmostEqual(plane_gap(a, b, model, model, normal), .005)
        b["up_slot"] = [1., 0., 0.]
        self.assertAlmostEqual(plane_gap(a, b, model, model, normal), -.025)

    def test_lane_transfer_checks_order_and_does_not_cross_into_adjacent_lane(self):
        from clearance_audit import lane_transfer_screen

        def contacts(pose):
            x, y, z = pose[:3, 3]
            self.assertEqual(x, 0.)
            if (y > .002 and z < .002) or (y < -.020 and z < .045):
                return [dict(obstacle="product_neighbor", depth_m=.0001)]
            return []

        scene = SimpleNamespace(contacts=contacts)
        model = SimpleNamespace(support_points=lambda: np.array([[0., .15, 0.]]))
        report = lane_transfer_screen(scene, np.eye(4), model)
        self.assertEqual(report["status"], "nominal_payload_candidate_found")
        self.assertFalse(report["motion_authorized"])
        self.assertTrue(all(r["phase"] == "shift" for r in report["trials"] if r["shift_along_lane_m"] > 0))
        self.assertTrue(all(r["phase"] == "withdraw" for r in report["trials"]
                            if r["shift_along_lane_m"] < 0 and r["lift_m"] == .030))
        self.assertTrue(any(r["status"] == "nominal_payload_path_clear" and r["lift_m"] == .050
                            for r in report["trials"]))

    def test_side_transition_refuses_to_invent_contact_when_surface_is_not_observed(self):
        from finger_support import screen_side_to_bottom

        deck = [dict(name="feed_level_dock_1", boxes=[
            dict(basis=np.eye(3), half=[.1, .1, .01], center=[0., 0., -.01])])]
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("x", 100., degrees=True).as_matrix()
        pose[:3, 3] = [0., .03, .10]
        model = SimpleNamespace(radius=np.array([.031]), support_points=lambda n: np.array([[0., 0., .05]]))
        result = screen_side_to_bottom(SimpleNamespace(contacts=lambda pose: []), pose, model, deck)
        self.assertEqual(result["status"], "no_sampled_toe_transition")
        self.assertEqual(result["trials"][0]["status"], "no_visual_body_patch_at_face")
        self.assertFalse(result["motion_authorized"])

    def test_single_finger_righting_does_not_assume_a_floating_rim_is_supported(self):
        from finger_support import bottom_rim_support

        deck = [dict(name="feed_level_dock_1", boxes=[
            dict(basis=np.eye(3), half=[.1, .1, .01], center=[0., 0., -.01])])]
        vector = np.array([.95, 0., -np.sqrt(1. - .95**2)])
        above = bottom_rim_support([0., 0., .08], vector, .115, .032, deck)
        self.assertEqual(above["status"], "bottom_rim_support_excluded")
        on_deck = bottom_rim_support([0., 0., .0575], [0., 0., 1.], .115, .032, deck)
        self.assertEqual(on_deck["status"], "bottom_rim_support_requires_verification")
        self.assertFalse(on_deck["motion_authorized"])

    def test_jaw_centering_does_not_apply_the_perpendicular_translation(self):
        from shared_exit import jaw_centered_grasp

        g = dict(xyz=[0., 0., .09], grasp_xyz=[.08, 0., .09], basis=np.eye(3).tolist())
        result = jaw_centered_grasp(g, np.array([.006, -.004, .003]))
        np.testing.assert_allclose(result["grasp_xyz"], [.08, -.004, .09])
        np.testing.assert_array_equal(result["basis"], g["basis"])
        partial = jaw_centered_grasp(g, np.array([.006, -.004, .003]), fraction=.6)
        np.testing.assert_allclose(partial["grasp_xyz"], [.08, -.0024, .09])

    def test_temporal_grasp_alignment_only_updates_center_and_rejects_incompatible_shape(self):
        from shared_exit import align_temporal_can_pose

        middle, axis = np.zeros(3), np.array([0., 0., 1.])
        tracked = dict(status="signed_axis_tracked", final=dict(center=[.006, 0., 0.],
                                                               signed_axis=[0., 0., -1.]))
        center, direction, evidence = align_temporal_can_pose(middle, axis, tracked)
        np.testing.assert_allclose(center, [.006, 0., 0.])
        np.testing.assert_array_equal(direction, axis)
        self.assertFalse(evidence["used_simulator_pose"])
        tracked["final"]["center"][0] = .02
        with self.assertRaises(Rejected):
            align_temporal_can_pose(middle, axis, tracked)

    def test_initial_fixture_pruning_keeps_uncertain_or_unselected_support(self):
        from held_cell_sweep import initial_fixture_rejector

        geom = [dict(name="gate", boxes=[dict(center=[0., 0., 0.], half=[.01, .01, .01], basis=np.eye(3))]),
                dict(name="deck", boxes=[dict(center=[0., 1., 0.], half=[.01, .02, .01], basis=np.eye(3))])]
        reject = initial_fixture_rejector(geom, {"gate"}, [[0., .025]])
        centers = np.array([[0., 0., 0.], [.06, 0., 0.], [0., 1., 0.]])
        axes = np.repeat([[0., 0., 1.]], 3, axis=0)
        np.testing.assert_array_equal(reject(centers, axes, [.001] * 3, 0.), [True, False, False])
        np.testing.assert_array_equal(reject(centers, axes, [.02] * 3, 0.), [False, False, False])

    def test_cell_sweep_distinguishes_new_inner_contact_from_clear_cell(self):
        from held_cell_sweep import cell_sweep

        cells = np.array([[.10, 0., 0., 0., 0.], [.24, 0., 0., 0., 0.]])
        theta = .50
        at = np.array([.1 * np.cos(theta), .1 * np.sin(theta), 0.])
        half = np.array([.006] * 3)
        obstacles = [dict(name="gate", bounds=[at - half, at + half],
                          boxes=[dict(center=at, basis=np.eye(3), half=half)])]
        result = cell_sweep(cells, np.zeros(5), .018, .012, [[0., .009]], obstacles,
                            np.zeros(3), np.array([0., 0., theta]), tolerance_m=.0005)
        self.assertEqual(result["continuous_clear_cells"], 1)
        self.assertEqual(result["cells_with_new_inner_overlap_after_clear_start"], 1)
        self.assertEqual(result["obstacle_breakdown"][0]["new_inner_from_clear"], 1)
        self.assertEqual(result["obstacle_breakdown"][0]["newly_certified_inner_overlap"], 1)

    def test_constrained_signed_axis_accepts_free_roll_and_rejects_reverse(self):
        from held_pose_envelope import signed_axis_rotation_rejector

        p = np.random.default_rng(33).uniform(-1., 1., (12, 3)) * [.02, .008, .05]
        rotate = Rotation.from_euler("zx", [149., 14.], degrees=True).as_matrix()
        q = p @ rotate.T + [0., .006, -.003]
        q[-2:] += .026
        up = rotate @ [0., 0., 1.]
        report, reject = signed_axis_rotation_rejector(p, q, [0., 0., 1.],
                                                       prior_axis_budget_deg=3., point_budget_m=.001)
        self.assertEqual(report["status"], "signed_axis_check_ready")
        np.testing.assert_array_equal(reject(None, np.stack((up, -up)), None, 0.), [False, True])
        np.testing.assert_array_equal(reject(None, np.stack((up, -up)), None, np.pi), [False, False])

    def test_radial_correspondences_reject_center_drift_hidden_from_axial_coordinates(self):
        from held_pose_envelope import axial_correspondence_rejector

        p = np.c_[np.repeat(.030, 10), np.zeros(10), np.linspace(-.04, .04, 10)]
        params = dict(prior_center_budget_m=.002, prior_axis_budget_deg=4., point_budget_m=.001)
        axial = axial_correspondence_rejector(p, p, [0., 0., 0.], [0., 0., 1.], **params)
        radial = axial_correspondence_rejector(p, p, [0., 0., 0.], [0., 0., 1.],
                                               radial_check=True, **params)
        center, axis = [[0., 0., 0.], [.026, 0., 0.]], [[0., 0., 1.], [0., 0., 1.]]
        np.testing.assert_array_equal(axial(np.array(center), np.array(axis), [0., 0., 0.], 0.), [False, False])
        np.testing.assert_array_equal(radial(np.array(center), np.array(axis), [0., 0., 0.], 0.), [False, True])

    def test_rigid_subset_rotation_caps_cover_true_axis_with_outlier_and_noise(self):
        from held_pose_envelope import closure_rotation_caps

        rng = np.random.default_rng(19)
        p = rng.uniform(-.042, .042, (12, 3))
        r = Rotation.from_euler("xy", [6., -12.], degrees=True).as_matrix()
        axis = r @ [0., 0., 1.]
        q = p @ r.T + [.006, -.003, .0] + rng.uniform(-.0004, .0004, (12, 3))
        q[-2:] += .025
        info, reject = closure_rotation_caps(p, q, [0., 0., 1.], prior_axis_budget_deg=3., point_budget_m=.001)
        self.assertEqual(info["status"], "rotation_cap_computed")
        self.assertGreater(info["viable_subsets"], 1)
        np.testing.assert_array_equal(reject(None, np.stack((axis, -axis)), None, 0.), [False, True])

    def test_axial_correspondences_keep_observed_end_label_but_honor_uncertainty(self):
        from held_pose_envelope import axial_correspondence_rejector

        line = np.c_[np.zeros((10, 2)), np.linspace(-.04, .04, 10)]
        shift = np.array([.004, .002, .001])
        reject = axial_correspondence_rejector(line, line + shift, [0., 0., 0.], [0., 0., 1.],
                                               prior_center_budget_m=.002, prior_axis_budget_deg=4.,
                                               point_budget_m=.001)
        axes = np.array([[0., 0., 1.], [0., 0., -1.]])
        candidates = np.stack((shift, shift))
        np.testing.assert_array_equal(reject(candidates, axes, [0., 0., 0.], 0.), [False, True])
        np.testing.assert_array_equal(reject(candidates, axes, [.08, 0., 0.], 0.), [False, False])

    def test_closure_subpixel_depth_does_not_blend_across_occlusion(self):
        from closure_tracking import read_surface

        obs = dict(wrist_depth_m=np.full((4, 4), .2), wrist_intrinsic_cv=np.eye(3),
                   wrist_world_from_camera_cv=np.eye(4), wrist_rgb=np.zeros((4, 4, 3), dtype=np.uint8))
        xy = np.array([[1.25, 1.25]])
        p, _, ok = read_surface(obs, "wrist", np.eye(4), xy, subpixel=True)
        np.testing.assert_allclose(p, [[.35, .35, .2]])
        self.assertTrue(ok[0])
        obs["wrist_depth_m"][2, 2] = .4
        p, _, _ = read_surface(obs, "wrist", np.eye(4), xy, subpixel=True)
        np.testing.assert_allclose(p, [[.30, .30, .20]])

    def test_closure_rgbd_fit_tracks_small_motion_with_an_outlier(self):
        from closure_tracking import track_rigid_pair

        points = np.random.default_rng(7).uniform(-.027, .027, (20, 3))
        rotation = Rotation.from_euler("x", 4., degrees=True).as_matrix()
        shift = np.array([.002, -.003, .001])
        fresh = points @ rotation.T + shift
        fresh[-2:] += .015
        result = track_rigid_pair(points, fresh, np.zeros(3))
        self.assertEqual(result["status"], "pair_matched")
        self.assertEqual(result["inliers"], 18)
        np.testing.assert_allclose(result["R"], rotation, atol=1e-10)
        np.testing.assert_allclose(result["t"], shift, atol=1e-10)
        points[:, 1:] = 0.
        self.assertEqual(track_rigid_pair(points, points, np.zeros(3))["status"], "tracking_stopped")

    def test_can_inner_sphere_only_excludes_surface_samples_buried_in_every_pose(self):
        from depth_free_space import buried_surface_samples

        points = np.array([[0., 0., .4], [.03, 0., .4]])
        center, axis = np.array([[0., 0., .4]]), np.array([[0., 0., 1.]])
        spine = np.array([[0., .025]])
        mask = buried_surface_samples(points, center, axis, [.001] * 3, .01, .003, spine)
        np.testing.assert_array_equal(mask, [[True, False]])
        mask = buried_surface_samples(points, center, axis, [.020] * 3, .01, .003, spine)
        self.assertFalse(mask.any())

    def test_depth_free_space_only_rejects_when_a_whole_cell_must_occlude(self):
        from depth_free_space import free_space_rejector

        k = np.array([[200., 0., 16.], [0., 200., 16.], [0., 0., 1.]])
        centers = np.array([[0., 0., .40], [0., 0., .70]])
        axes = np.array([[0., 0., 1.], [0., 0., -1.]])
        spine = np.array([[0., .024]])
        depth = np.full((32, 32), .55)
        check = free_space_rejector(depth, k, np.eye(4), spine)
        np.testing.assert_array_equal(check(centers, axes, [.001] * 3, .01, .001), [True, False])
        np.testing.assert_array_equal(check(centers, axes, [.020] * 3, .01, .001), [False, False])
        depth[12:20, 12:20] = np.nan
        missing = free_space_rejector(depth, k, np.eye(4), spine)
        self.assertFalse(missing(centers, axes, [.001] * 3, .01, .001).any())

    def test_held_bound_rejects_first_intersection_during_candidate_move(self):
        try:
            import mplib
        except ImportError:
            self.skipTest("requires MPlib")
        from held_pose_envelope import check_payload_bound
        from mplib.collision_detection.fcl import Box, CollisionObject, FCLObject

        gate = FCLObject("fixed_gate", mplib.Pose(p=[.10, 0., 0.]),
                         [CollisionObject(Box([.02, .02, .02]))], [mplib.Pose()])
        scene = SimpleNamespace(plan_from_slot=np.eye(4), obstacles=[("fixed_gate", gate)])
        move = np.eye(4)
        move[0, 3] = .09
        result = check_payload_bound(scene, [[-.02] * 3, [.02] * 3], [np.eye(4), move])
        self.assertEqual(result["status"], "payload_bound_overlaps")
        self.assertEqual(result["obstacles"], ["fixed_gate"])
        self.assertEqual(result["step"], 1)

    def test_can_pose_envelope_does_not_treat_earlier_direction_as_held_measurement(self):
        from held_pose_envelope import can_pose_envelope

        angle = np.linspace(0., 2. * np.pi, 30, endpoint=False)
        center = np.array([.031, .058, .065])
        points = center + np.c_[.030 * np.cos(angle), .030 * np.sin(angle), np.linspace(-.045, .045, len(angle))]
        pads = [[[.058, .047, .049], [.064, .069, .081]], [[-.002, .047, .049], [.004, .069, .081]]]
        result = can_pose_envelope(points, pads, .057, .030, [0., 0., 1.], max_cells=20_000)
        self.assertEqual(result["status"], "outer_pose_bounds")
        self.assertFalse(result["motion_authorized"])
        np.testing.assert_allclose(result["axis_angle_from_preclose_deg"], [0., 180.], atol=1.)
        lo, hi = np.asarray(result["center_bounds_slot_m"])
        self.assertTrue(np.all(lo <= center) and np.all(hi >= center))
        lo, hi = np.asarray(result["payload_bounds_slot_m"])
        self.assertTrue(np.all(points >= lo) and np.all(points <= hi))

    def test_signed_held_fit_does_not_label_axis_without_temporal_track(self):
        from post_close import refit_signed_held_can

        result = refit_signed_held_can(None, None, None, {"status": "temporal_axis_unresolved"})
        self.assertEqual(result["status"], "signed_held_unresolved")
        self.assertNotIn("signed_axis_slot", result)

    def test_tip_axis_tracks_past_horizontal_but_does_not_guess_through_dropout(self):
        from tip_axis_tracking import resolve_sequence

        tilt = [0., 30., 66., 100., 106., 105., 105., 105., 105.]
        rows = [dict(tick=i, center=[.025, .035, .060],
                     axis=(((-1.) ** i) * Rotation.from_euler("x", a, degrees=True).apply([0., 0., 1.])).tolist())
                for i, a in enumerate(tilt)]
        track = resolve_sequence(rows)
        self.assertEqual(track["status"], "signed_axis_tracked")
        self.assertLess(track["final"]["signed_axis"][2], -.2)
        self.assertEqual(resolve_sequence([rows[0], *rows[2:]])["status"], "temporal_axis_unresolved")

    def test_mobile_rim_changes_turn_plane_without_changing_landing_orientation(self):
        from local_righting import probe_mobile_rim_righting, turn_heading_bias

        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 60., degrees=True).as_matrix()
        start[:3, 3] = [0., .06, .017]
        model = SimpleNamespace(radius=np.array([.012, .015]))

        def contacts(pose):
            tilt = float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.))))
            if 46. < tilt < 54. and pose[0, 2] < .020:
                return [dict(obstacle="fixed_gate", depth_m=.0001)]
            if tilt < .01 and pose[2, 3] < 0.:
                return [dict(obstacle="feed_level_dock", depth_m=-float(pose[2, 3]))]
            return []

        scene = SimpleNamespace(contacts=contacts)
        direct = probe_mobile_rim_righting(scene, start, model, .06, .12, beam_size=8)
        detour = probe_mobile_rim_righting(scene, start, model, .06, .12, beam_size=8, heading_peak_deg=12.)
        self.assertEqual(direct["status"], "no_connected_turn_in_search")
        self.assertEqual(detour["status"], "nominal_upright_support")
        np.testing.assert_allclose(np.asarray(detour["waypoints"][-1])[:3, :3], np.eye(3), atol=1e-10)
        self.assertEqual(turn_heading_bias(0., 60., -12.), 0.)
        self.assertEqual(turn_heading_bias(1., 60., -12.), 0.)

    def test_mobile_rim_can_clear_an_entry_obstacle_before_turning(self):
        from local_righting import probe_mobile_rim_righting

        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 60., degrees=True).as_matrix()
        start[:3, 3] = [0., .06, .017]
        model = SimpleNamespace(radius=np.array([.012, .015]))

        def contacts(pose):
            x, _, z = pose[:3, 3]
            tilt = float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.))))
            if 0.05 < 60. - tilt < 4. and x > -.0012:
                return [dict(obstacle="entry_block", depth_m=.0001)]
            if tilt < .01 and z < 0.:
                return [dict(obstacle="feed_level_dock", depth_m=-float(z))]
            return []

        scene = SimpleNamespace(contacts=contacts)
        early_turn = probe_mobile_rim_righting(scene, start, model, .06, .12, beam_size=8, fine_start=True)
        translation = probe_mobile_rim_righting(scene, start, model, .06, .12, beam_size=8,
                                                fine_start=True, entry_steps=4)
        self.assertEqual(early_turn["angle_reached_deg"], 0.)
        self.assertEqual(translation["status"], "nominal_upright_support")
        self.assertFalse(translation["motion_authorized"])

    def test_fine_mobile_rim_uses_submillimeter_entry_that_coarse_grid_misses(self):
        from local_righting import probe_mobile_rim_righting

        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 60., degrees=True).as_matrix()
        start[:3, 3] = [0., .06, .017]
        model = SimpleNamespace(radius=np.array([.012, .015]))

        def contacts(pose):
            x, _, z = pose[:3, 3]
            tilt = np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.)))
            if .30 < 60. - tilt < 3. and not -.00075 < x < -.0002:
                return [dict(obstacle="narrow_entry", depth_m=.0001)]
            if tilt < .01 and z < 0.:
                return [dict(obstacle="feed_level_dock", depth_m=-float(z))]
            return []

        scene = SimpleNamespace(contacts=contacts)
        coarse = probe_mobile_rim_righting(scene, start, model, .06, .12, beam_size=8)
        fine = probe_mobile_rim_righting(scene, start, model, .06, .12, beam_size=8, fine_start=True)
        self.assertEqual(coarse["status"], "no_connected_turn_in_search")
        self.assertEqual(fine["status"], "nominal_upright_support")
        self.assertFalse(fine["motion_authorized"])

    def test_mobile_rim_rejects_gap_too_small_even_without_contact(self):
        from local_righting import probe_mobile_rim_righting

        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 60., degrees=True).as_matrix()
        start[:3, 3] = [0., .06, .017]
        scene = SimpleNamespace(contacts=lambda pose: [])
        model = SimpleNamespace(radius=np.array([.012, .015]))
        result = probe_mobile_rim_righting(scene, start, model, .060, .120,
                                           beam_size=4, gate_gap=lambda pose: .0001)
        self.assertEqual(result["status"], "no_connected_turn_in_search")
        self.assertLess(result["angle_reached_deg"], 12.)
        self.assertIn("gate_clearance_margin", dict(result["blocking_samples"]))
        result = probe_mobile_rim_righting(scene, start, model, .060, .120,
                                           beam_size=4, neighbor_gap=lambda pose: .00014)
        self.assertEqual(result["angle_reached_deg"], 0.)
        self.assertIn("neighbor_clearance_margin", dict(result["blocking_samples"]))

    def test_controlled_descent_checks_the_space_between_hover_and_deck(self):
        from local_righting import descend_to_dock

        pose = np.eye(4)
        pose[:3, 3] = [0., .06, .044]

        def contacts(obj):
            z = obj[2, 3]
            if .021 < z < .024:
                return [dict(obstacle="fixed_gate", depth_m=.001)]
            if z < 0.:
                return [dict(obstacle="feed_level_dock", depth_m=-float(z))]
            return []

        scene = SimpleNamespace(contacts=contacts)
        self.assertEqual(descend_to_dock(scene, pose, .015, .060, .120)["status"],
                         "upright_foot_beyond_descent_budget")
        self.assertEqual(descend_to_dock(scene, pose, .015, .060, .120, max_descent_m=.090)["status"],
                         "descent_collision")

    def test_mobile_rim_detours_around_intermediate_gate_and_reaches_deck(self):
        from local_righting import probe_fixed_rim_righting, probe_mobile_rim_righting

        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 60., degrees=True).as_matrix()
        start[:3, 3] = [0., .06, .017]
        model = SimpleNamespace(radius=np.array([.012, .015]))

        def contacts(pose):
            tilt = np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.)))
            if 15. < tilt < 45. and pose[0, 3] > -.005:
                return [dict(obstacle="fixed_gate", depth_m=.001)]
            if tilt < .01 and pose[2, 3] < 0.:
                return [dict(obstacle="feed_level_dock", depth_m=-float(pose[2, 3]))]
            return []

        scene = SimpleNamespace(contacts=contacts)
        fixed = probe_fixed_rim_righting(scene, start, model, .060, .120)
        self.assertTrue(all(t["status"] == "turn_collision" for t in fixed["trials"]))
        moving = probe_mobile_rim_righting(scene, start, model, .060, .120)
        self.assertEqual(moving["status"], "nominal_upright_support")
        self.assertFalse(moving["motion_authorized"])
        self.assertLessEqual(moving["support_foot_slot_m"][2], 0.)

    def test_local_righting_reports_landing_without_requiring_detector_envelope(self):
        from recovery_acceptance import local_righting_score

        poses = [np.eye(4) for _ in range(24)]
        for pose in poses:
            pose[:3, 3] = [.018, .070, .0]
        poses[0][:3, :3] = Rotation.from_euler("y", 95., degrees=True).as_matrix()
        phases = ["approach", "right", "release", "withdraw"] + ["standing"] * 20
        ticks = [dict(tick=i, actor_pose_slot=p.tolist(), phase=phase, held=False,
                      arm_supporting=False, hand_withdrawn=phase == "standing", target_neighbor_contact=False,
                      neighbor_disturbed=False, on_deck_support=True, non_target_arm_contacts=[],
                      new_product_contacts=[]) for i, (phase, p) in enumerate(zip(phases, poses))]
        bounds = ((-.024, .024), (.05, .08))
        self.assertEqual(local_righting_score(ticks)["status"], "local_righting_verified")
        self.assertEqual(local_righting_score(ticks, placement_xy_bounds_m=bounds)["status"],
                         "local_righting_verified")
        wrong_lane = local_righting_score(ticks, placement_xy_bounds_m=((-0.01, .01), (.05, .08)))
        self.assertEqual(wrong_lane["status"], "local_righting_verified")
        self.assertFalse(wrong_lane["landing_diagnostics"]["in_original_placement_zone"])
        wrong_depth = local_righting_score(ticks, placement_xy_bounds_m=((-0.024, .024), (.02, .05)))
        self.assertEqual(wrong_depth["status"], "local_righting_verified")
        self.assertFalse(wrong_depth["landing_diagnostics"]["in_original_placement_zone"])
        with self.assertRaises(ValueError):
            local_righting_score(ticks, placement_xy_bounds_m=((0., 0.), (.05, .08)))
        ticks[2]["non_target_arm_contacts"] = [{"other": "right_guide", "impulse_ns": .004}]
        self.assertEqual(local_righting_score(ticks, placement_xy_bounds_m=bounds)["status"],
                         "local_righting_not_verified")
        del ticks[2]["non_target_arm_contacts"]
        self.assertEqual(local_righting_score(ticks, placement_xy_bounds_m=bounds)["status"],
                         "local_righting_not_evaluated")

    def test_fixed_rim_righting_refuses_neighbor_contact(self):
        from local_righting import probe_fixed_rim_righting

        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("x", 96., degrees=True).as_matrix()
        start[:3, 3] = [0., .055, .018]
        model = SimpleNamespace(radius=np.array([.025, .028]))

        def contacts(pose):
            if np.allclose(pose, start):
                return []
            return [dict(obstacle="food.neighbor", depth_m=.0001)]

        result = probe_fixed_rim_righting(SimpleNamespace(contacts=contacts), start, model, .060, .120)
        self.assertFalse(result["motion_authorized"])
        self.assertEqual([x["status"] for x in result["trials"]], ["turn_collision"] * 9)

    def test_staged_translation_follows_lane_then_lift_then_retreat(self):
        from relative_clearance import staged_translation_audit

        poses = []

        def contacts(pose):
            poses.append(pose.copy())
            return []

        report = staged_translation_audit(SimpleNamespace(contacts=contacts), np.eye(4),
                                          (.001,), (.003,), retreat_m=.002)
        route, = report["routes"]
        self.assertEqual(route["status"], "geometry_clear")
        self.assertFalse(report["motion_authorized"])
        np.testing.assert_allclose(poses[2][:3, 3], [0., .001, 0.])
        np.testing.assert_allclose(poses[-1][:3, 3], [0., -.001, .003])
        np.testing.assert_allclose(poses[-1][:3, :3], np.eye(3))

    def test_staged_translation_rejects_return_to_initial_support(self):
        from relative_clearance import staged_translation_audit

        def contacts(pose):
            _, y, z = pose[:3, 3]
            if z == 0. or (z >= .0029 and y <= 0.):
                return [dict(obstacle="cola_guide_deck", depth_m=.0002)]
            return []

        report = staged_translation_audit(SimpleNamespace(contacts=contacts), np.eye(4),
                                          (.001,), (.003,), retreat_m=.002)
        route, = report["routes"]
        self.assertEqual((route["status"], route["phase"]), ("rejected", "retreat"))

    def test_payload_sweep_only_allows_separating_original_support(self):
        from types import SimpleNamespace

        shelf = ("payload", "shelf")
        plan = np.zeros((2, 7))
        world = SimpleNamespace(set_qpos_all=lambda _: None)
        with patch("carry_check.contact_depths", side_effect=[{shelf: .0019}, {}, {}, {}]):
            self.assertEqual(verify_sweep(world, plan[0], plan, {shelf: .002}), 4)
        for events in ([{shelf: .0022}], [{}, {shelf: .001}], [{("payload", "neighbor"): .001}]):
            with patch("carry_check.contact_depths", side_effect=events):
                with self.assertRaises(Rejected):
                    verify_sweep(world, plan[0], plan, {shelf: .002})

    def test_free_space_rejects_early_geometry_and_allows_occlusion(self):
        grid = np.linspace(-.11, .11, 24)
        x, y = np.meshgrid(grid, grid)
        points = np.c_[x.ravel(), y.ravel(), np.full(x.size, .6)]
        k = np.array([[75., 0., 32.], [0., 75., 32.], [0., 0., 1.]])
        open_space = DepthView.measured(np.full((64, 64), .9), k, np.eye(4))
        behind_occluder = DepthView.measured(np.full((64, 64), .4), k, np.eye(4))
        self.assertGreater(open_space.conflict(points)["conflict_rate"], .99)
        self.assertEqual(behind_occluder.conflict(points)["conflict_rate"], 0.)

    def test_retime_keeps_endpoint_with_original_dynamic_limits(self):
        start = np.zeros(7)
        path = np.full((2, 7), [[.12] * 7, [.2] * 7])
        timed = stretch(path, start, .05, budget=65)
        np.testing.assert_allclose(timed[-1], path[-1], rtol=0., atol=1e-12)
        v = np.diff(np.vstack((start, timed)), axis=0) / .05
        a = np.diff(np.vstack((start, v, start)), axis=0) / .05
        self.assertLessEqual(np.abs(v).max(), .9)
        self.assertLessEqual(np.abs(a).max(), 2.5)

    def test_three_shapes_and_clear_shelf(self):
        for shape in ("bottle","can","carton"):
            with self.subTest(shape=shape):
                pre,post,rotation,top=tilted(shape)
                r,t,ev=register(pre,post,top)
                self.assertGreater(r[:,2]@rotation[:,2],.98)
                self.assertLess(ev["error_m"],.003)
                p=plan(pre,post,[[-.02,.02,.07],[.02,.08,.11]],.11,.295,top)
                self.assertEqual(p["status"],"planned")
                turns=[x for stage,x,_ in p["waypoints"] if stage=="right_outside"]
                self.assertTrue(all(x[1]<-.15 for x in turns))
                self.assertEqual(p["waypoints"][-2][0],"place")

    def test_symmetric_can_cannot_infer_top(self):
        a,b,_,_=tilted("can")
        with self.assertRaisesRegex(Rejected,"ambiguous"):
            register(a,b)

    def test_out_of_dataset_reference_or_insufficient_aisle(self):
        a,b,_,top=tilted("bottle")
        with self.assertRaisesRegex(Rejected,"return envelope"):
            plan(a,b,[[.02,.02,.07],[.04,.08,.11]],.11,.295,top)
        with self.assertRaisesRegex(Rejected,"shelf face"):
            plan(a,b,[[-.02,.02,.07],[.02,.08,.11]],.11,.08,top)

    def test_multiple_objects_and_empty_depth(self):
        p=sample("bottle")
        with self.assertRaisesRegex(Rejected,"multiple"):
            isolate(np.vstack((p,p+[.15,0,0])))
        d=np.ones((8,8))
        result=foreground(d,d,np.eye(3),np.eye(4),[[-1,-1,0],[9,9,2]])
        self.assertEqual(len(result),0)
        d[3,4]=.6
        result=foreground(d,np.ones_like(d),np.eye(3),np.eye(4),[[-1,-1,0],[9,9,2]])
        np.testing.assert_allclose(result,[[2.4,1.8,.6]])

    def test_no_motion_without_simulator(self):
        with self.assertRaisesRegex(Rejected,"no verified simulator"):
            run(object(),{"status":"planned"},None)

    def test_color_disambiguation_refuses_two_matching_packages(self):
        a = sample("can")
        b = a + [.15, 0., 0.]
        red = np.tile([190, 24, 15], (len(a), 1)).astype(np.uint8)
        green = np.tile([23, 170, 16], (len(b), 1)).astype(np.uint8)
        reference = color_signature(red)
        selected, scores = color_ranked_component(np.vstack((a, b)), np.vstack((red, green)), reference)
        self.assertLess(np.max(np.abs(selected[:, 0])), .030)
        self.assertGreater(scores[0]["color_similarity"], .95)
        selected, _ = color_ranked_component(np.vstack((a, b)), np.vstack((red, red)), reference)
        self.assertIsNone(selected)

    def test_guard_does_not_open_over_unsupported_object(self):
        class MockSimulation:
            simulator_only=True
            released=False
            stopped=False
            def matches_dataset_start(self,start): return start=="known"
            def check_entire_path(self,p): return [(n,x) for n,x,r in p["waypoints"]]
            def station_locked_and_safe(self): return True
            def move_guarded(self,*a): return True
            def close_and_observe_attachment(self): return True
            def verify_support_before_release(self): return False
            def stop_holding(self): self.stopped=True
            def release(self): self.released=True
        mock=MockSimulation()
        p={"status":"planned","waypoints":[("grasp",None,None),("place",None,None)]}
        with self.assertRaisesRegex(Rejected,"dataset start"):
            run(mock,p,"wrong")
        self.assertEqual(run(mock,p,"known"),"placement_unverified")
        self.assertTrue(mock.stopped)
        self.assertFalse(mock.released)

    def test_shared_egress_rejects_route_that_only_clears_for_one_sign(self):
        from shared_exit import SharedExitCheck, make_poses

        center = np.array([.07, .08, .04])
        axis = np.array([.8, .6, 0.])
        poses = make_poses(center, axis, .115)
        self.assertEqual(len(poses), 2)
        for pose, sign in zip(poses, (-1, 1)):
            np.testing.assert_allclose(pose[:3, 2], sign * axis, atol=1e-12)
            np.testing.assert_allclose(pose[:3, 3] + .0575 * pose[:3, 2], center, atol=1e-12)

        q = np.zeros(9)
        check = SimpleNamespace(indices=list(range(7)), jaws=[7, 8], label="target",
                                b=None, world=None, planner=None, frame=np.eye(4),
                                approach=lambda *x: 8, closure=lambda *x: {}, place=lambda *x, **kw: None)
        path = dict(status="extraction_path_validated", lift_path=[q[:7]], withdraw_path=[q[:7]])
        with patch("shared_exit.plan_egress", return_value=path) as planned, \
                patch("shared_exit.verify_sweep", side_effect=Rejected("opposite sign contacts shelf")) as sweep:
            result = SharedExitCheck.check(check, poses, [[], []], {}, {"terminal_q": q},
                                           SimpleNamespace(radius=np.array([.033])), 0.)
        self.assertEqual(result["status"], "shared_egress_rejected")
        self.assertEqual(planned.call_count, 2)
        self.assertEqual(sweep.call_count, 2)

    def test_overhead_insertion_visits_high_waypoint_before_descent(self):
        from pregrasp_check import insertion_points
        from shared_exit import overhead_routes

        grasp = {"grasp_xyz": [.05, .11, .07]}
        for path in overhead_routes([grasp]):
            samples = list(insertion_points(path))
            high = [p for segment, p in samples if segment == 1]
            descent = [p for segment, p in samples if segment == 2]
            np.testing.assert_allclose(high[-1], path["via_xyz"][0])
            np.testing.assert_allclose(descent[-1], grasp["grasp_xyz"])
            self.assertTrue(all(abs(p[2] - high[-1][2]) < 1e-12 for p in high))
            self.assertTrue(all(np.linalg.norm(p[:2] - descent[-1][:2]) < 1e-12 for p in descent))
            self.assertLessEqual(np.linalg.norm(np.diff([path["xyz"], *high, *descent], axis=0),
                                                axis=1).max(), .009000001)

    def test_held_fit_keeps_both_end_hypotheses(self):
        from post_close import signed_residual
        from radial_pose import RadialProfile

        p = RadialProfile(np.array([0., .05, .10]), np.array([.029, .029, .018]))
        points = p.support_points()
        mid = np.array([0., 0., .05])
        up = np.array([0., 0., 1.])
        a = signed_residual(p, points, mid, up)
        b = signed_residual(p, points, mid, -up)
        np.testing.assert_allclose(a, b[::-1], atol=1e-12)
        self.assertGreater(np.max(abs(a[0] - a[1])), .005)

    def test_grasp_visibility_counts_occlusion_in_front_not_behind(self):
        import trimesh
        from grasp_visibility import predicted_pixels

        target = trimesh.creation.box(extents=[.20, .20, .04])
        target.apply_translation([0., 0., .60])
        block = trimesh.creation.box(extents=[.20, .20, .04])
        block.apply_translation([0., 0., .40])
        k = np.array([[40., 0., 32.], [0., 40., 32.], [0., 0., 1.]])
        args = (np.eye(4), k, (64, 64), np.array([0., 1., 0.]), np.array([0., 0., .60]))
        hidden = predicted_pixels(target, block, *args)
        self.assertGreater(hidden["target_pixels"], 18)
        self.assertEqual(hidden["visible_pixels"], 0)
        block.apply_translation([0., 0., .50])
        clear = predicted_pixels(target, block, *args)
        self.assertEqual(clear["target_pixels"], clear["visible_pixels"])

    def test_held_neutral_surface_must_precede_known_occluders(self):
        import trimesh
        from grasp_visibility import outside_occluder_depth

        occluder = trimesh.creation.box(extents=[.2, .2, .02])
        occluder.apply_translation([0., 0., .5])
        points = np.array([[0., 0., .48], [0., 0., .485], [0., 0., .52], [.3, 0., .5]])
        np.testing.assert_array_equal(outside_occluder_depth(occluder, np.zeros(3), points),
                                      [True, False, False, True])

    def test_texture_screen_rejects_neutral_surface_even_when_visible(self):
        import trimesh
        from PIL import Image
        from grasp_visibility import match_rendered_texture, predicted_pixels

        mesh = trimesh.Trimesh(vertices=[[-1., -1., .5], [1., -1., .5], [0., 1., .5]], faces=[[0, 1, 2]],
                               process=False)
        palette = np.zeros(13)
        palette[0] = 1.
        for rgb, expected in (((210, 10, 10), True), ((160, 160, 160), False)):
            material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (2, 2), rgb))
            mesh.visual = trimesh.visual.TextureVisuals(uv=[[0., 0.], [1., 0.], [.5, 1.]], material=material)
            vote = match_rendered_texture(mesh, np.zeros(3), np.array([[0., 0., 1.]]), np.array([.5]), palette)
            self.assertEqual(vote.tolist(), [expected])
            k = np.array([[40., 0., 16.], [0., 40., 16.], [0., 0., 1.]])
            r = predicted_pixels(mesh, trimesh.Trimesh(), np.eye(4), k, (32, 32),
                                 np.array([0., 1., 0.]), np.array([0., 0., .5]), palette)
            self.assertEqual(r["visible_pixels"] > 0, expected)

    def test_depth_agreement_cannot_be_faked_by_occlusion_or_missing_pixels(self):
        from held_depth_agreement import appears_in_front, projected_depths, same_measured_surface

        z = np.full(5, .5)
        depths = np.array([[.52, .52, .52, .52], [.5, .5, .5, .5], [.5, .49, .5, .5],
                           [np.nan, .52, np.nan, .52], [.52, .52, .5, .52]])
        np.testing.assert_array_equal(appears_in_front(z, depths), [True, False, False, False, False])
        np.testing.assert_array_equal(same_measured_surface(z, depths), [False, True, False, False, True])
        k = np.array([[100., 0., 1.5], [0., 100., 1.5], [0., 0., 1.]])
        obs = dict(head_depth_m=np.full((4, 4), .5), head_intrinsic_cv=k, head_world_from_camera_cv=np.eye(4))
        points = np.array([[0., 0., .5], [.03, 0., .5], [0., 0., -.5]])
        measured, reprojected = projected_depths(points, obs, "head", np.eye(4))
        np.testing.assert_array_equal(same_measured_surface(measured, reprojected), [True, False, False])

    def test_egress_pitch_keeps_payload_center_at_rotation_knot(self):
        from carry_check import pivot_samples

        lever = np.array([0., -.070, .11])
        center_offset = np.array([-.014, -.005, .031])
        nodes = [center_offset, center_offset]
        poses = list(pivot_samples(nodes, [0., np.deg2rad(19.)], [1., 0., 0.], lever))
        for offset, rot in poses:
            if rot.magnitude() > 1e-9:
                np.testing.assert_allclose(offset + lever - rot.apply(lever), center_offset, atol=1e-12)
        offset, rot = poses[-1]
        self.assertLess(offset[2], center_offset[2])
        self.assertAlmostEqual(np.rad2deg(rot.magnitude()), 19.)

    def test_short_pivot_audit_rejects_nonseparating_or_unconfirmed_gate(self):
        from clearance_audit import pivot_contact_audit

        class Gate:
            def contacts(self, pose):
                remaining = .002 - pose[2, 3]
                return [dict(obstacle="cola_gate_2_176", depth_m=remaining)] if remaining > 0. else []

        trial = dict(move_slot_m=[0., 0., .006], axis_slot=[0., 0., 1.], degrees=4.)
        audit = pivot_contact_audit(Gate(), np.eye(4), np.zeros(3), [trial], {"cola_gate_2"})
        self.assertEqual(audit["trials"][0]["status"], "geometry_clear")
        bad = dict(trial, move_slot_m=[0., 0., .003])
        audit = pivot_contact_audit(Gate(), np.eye(4), np.zeros(3), [bad], {"cola_gate_2"})
        self.assertEqual(audit["trials"][0]["status"], "rejected")
        self.assertEqual(pivot_contact_audit(Gate(), np.eye(4), np.zeros(3), [trial], set())["status"],
                         "initial_overlap")

    def test_exact_depth_refit_applies_translation_to_ray_distance(self):
        import trimesh
        from trimesh.ray.ray_pyembree import RayMeshIntersector
        from metric_depth_refit import camera_ray_lengths, delta_pose

        mesh = trimesh.creation.box(extents=[.1, .1, .04])
        mesh.apply_translation([0., 0., .5])
        intersector = RayMeshIntersector(mesh)
        rays = np.array([[0., 0., 1.], [1., 0., 0.]])
        moved = delta_pose(np.eye(4), np.zeros(3), np.array([0., 0., .004, 0., 0., 0.]))
        lengths = camera_ray_lengths(intersector, np.zeros(3), rays, moved)
        self.assertAlmostEqual(lengths[0], .484, places=5)
        self.assertTrue(np.isnan(lengths[1]))

    def test_frame_audit_measures_local_pose_change(self):
        from scene_alignment_audit import transform_delta

        base = np.eye(4)
        base[:3, :3] = Rotation.from_euler("z", 40., degrees=True).as_matrix()
        tip = np.eye(4)
        tip[:3, :3] = Rotation.from_euler("y", 2., degrees=True).as_matrix()
        tip[0, 3] = .003
        report = transform_delta(base, base @ tip)
        self.assertAlmostEqual(report["translation_m"], .003)
        self.assertAlmostEqual(report["rotation_deg"], 2.)

    def test_depth_backprojection_can_use_calibrated_pixel_center(self):
        from close_refit import depth_points

        k = np.array([[100., 0., .5], [0., 100., .5], [0., 0., 1.]])
        obs = dict(head_depth_m=np.array([[.5]]), head_rgb=np.zeros((1, 1, 3), dtype=np.uint8),
                   head_intrinsic_cv=k, head_world_from_camera_cv=np.eye(4))
        p, _, _ = depth_points(obs, "head", np.eye(4), pixel_center=.5)
        self.assertTrue(np.allclose(p, [[0., 0., .5]]))
        old, _, _ = depth_points(obs, "head", np.eye(4))
        self.assertTrue(np.allclose(old, [[-.0025, -.0025, .5]]))

    def test_texture_roll_requires_contrast_and_enough_depth_matches(self):
        from bottle_roll import red_opponent, texture_correlation

        rgb = np.tile(np.array([[240, 30, 40], [180, 180, 180]], dtype=np.uint8), (30, 1))
        seen = red_opponent(rgb)
        both = np.ones(len(seen), dtype=bool)
        self.assertAlmostEqual(texture_correlation(seen, seen, both)["correlation"], 1.)
        self.assertIsNone(texture_correlation(seen, np.zeros_like(seen), both)["correlation"])
        partial = seen.copy()
        partial[:20] = np.nan
        self.assertIsNone(texture_correlation(seen, partial, both)["correlation"])

    def test_closure_roll_compares_pose_not_texture_offset(self):
        from closure_roll_audit import axial_change

        a, b = np.eye(4), np.eye(4)
        header = Rotation.from_euler("y", 54., degrees=True)
        a[:3, :3] = (header * Rotation.from_euler("z", 177., degrees=True)).as_matrix()
        b[:3, :3] = (header * Rotation.from_euler("z", -179., degrees=True)).as_matrix()
        b[:3, 3] = [.01, 0., 0.]
        self.assertAlmostEqual(axial_change(a, b), 4.)

    def test_motion_uncertainty_separates_axial_roll_from_tilt_radius(self):
        from micro_clearance import displacement_margin

        m = displacement_margin(.04, .28, center_box_m=.001, tilt_box_deg=0., roll_radius_deg=5.)
        self.assertAlmostEqual(m["translation_m"], np.sqrt(3.) * .001)
        self.assertAlmostEqual(m["tilt_m"], 0.)
        self.assertAlmostEqual(m["axial_roll_m"], .08 * np.sin(np.deg2rad(2.5)))
        self.assertGreater(m["total_m"], .005)

    def test_relative_depth_cannot_measure_two_surfaces_on_one_ray(self):
        from relative_clearance import depth_visibility

        k = np.array([[100., 0., 1.5], [0., 100., 1.5], [0., 0., 1.]])
        depth = np.full((4, 4), .5)
        visible = depth_visibility(np.array([[0., 0., .5], [0., 0., .51]]), np.eye(4), k, depth)
        self.assertEqual(visible["surfaces"][1]["status"], "occluded")
        self.assertFalse(visible["two_surface_rays_resolved"])

    def test_relative_gap_separation_lp_respects_motion_budget(self):
        from relative_clearance import separating_twist

        a = dict(closest_slot_m=[[0., 0., 0.], [-.001, 0., 0.]], gap_m=.001)
        b = dict(closest_slot_m=[[0., 0., 0.], [0., 0., -.001]], gap_m=.001)
        move, turn, gain = separating_twist([a, b], np.zeros(3), .15)
        np.testing.assert_allclose(move, [.0015, 0., .0015])
        self.assertAlmostEqual(gain, .0015)
        np.testing.assert_allclose(turn, 0.)

    def test_smooth_carry_timing_preserves_end_and_motion_limits(self):
        from carry_check import smooth_carry_timing

        start = np.zeros(7)
        poses = np.array([[.04, .01, 0., 0., 0., 0., 0.],
                         [.08, .08, 0., 0., 0., 0., 0.],
                         [.08, .14, 0., 0., 0., 0., 0.],
                         [.03, .14, 0., 0., 0., 0., 0.]])
        dt = .05
        timed = smooth_carry_timing(poses, start, dt, 120)
        np.testing.assert_allclose(timed[-1], poses[-1], atol=1e-12)
        padded = np.vstack((start, start, timed, timed[-1]))
        self.assertLessEqual(np.abs(np.diff(padded, axis=0)).max() / dt, .9)
        self.assertLessEqual(np.abs(np.diff(padded, n=2, axis=0)).max() / (dt * dt), 2.5)

    def test_upright_hover_does_not_claim_release_or_allow_new_support(self):
        from local_righting import check_route, contact_gate
        from radial_pose import RadialProfile

        class Empty:
            def contacts(self, _):
                return []

        model = RadialProfile(np.array([0., .115]), np.array([.033, .033]))
        fallen = np.eye(4)
        fallen[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        fallen[:3, 3] = [0., .04, .04]
        result = check_route(Empty(), fallen, model, (0., .037), (.015, .03), .065, 0., (0., -.004, .005))
        self.assertEqual(result["status"], "geometry_path_found")
        np.testing.assert_allclose(result["upright_bottom_slot_m"], [0., .037, .002])
        moving = check_route(Empty(), fallen, model, (0., .037), (.015, .03), .065, 0.,
                             (0., -.004, .005), turn_translation=(-.018, -.06, .02))
        self.assertEqual(moving["status"], "geometry_path_found")
        np.testing.assert_allclose(moving["upright_bottom_slot_m"], result["upright_bottom_slot_m"])
        self.assertEqual(sum(s["phase"] == "righting_rotation" for s in moving["waypoints"]), 2)
        self.assertFalse(contact_gate([{"obstacle": "neighbor", "depth_m": .0001}], {}, True))
        self.assertFalse(contact_gate([{"obstacle": "feed_level_dock", "depth_m": 0.}], {"feed_level_dock": .001}, False))

    def test_upright_chain_requires_independent_standing_and_original_pick_events(self):
        from recovery_acceptance import original_pick_score, standing_after_release

        pose = np.eye(4)
        pose[1, 3] = .035
        rows = [dict(tick=i, actor_pose_slot=pose, held=False, arm_supporting=False, hand_withdrawn=True,
                     target_neighbor_contact=False, neighbor_disturbed=False, on_deck_support=True)
                for i in range(20)]
        self.assertEqual(standing_after_release(rows[:-1], (.02, .05))["status"], "standing_not_evaluated")
        self.assertEqual(standing_after_release(rows, (.02, .05))["status"], "standing_verified")
        rows[-1]["arm_supporting"] = True
        self.assertEqual(standing_after_release(rows, (.02, .05))["status"], "standing_failed")
        trial = dict(reached_grasp=True, held_clear=True)
        events = [dict(event=dict(held=True, clearance_m=.018, target_neighbor_contact=False)) for _ in range(6)]
        self.assertTrue(original_pick_score(events, trial)["held_clear"])
        events[-1]["event"]["target_neighbor_contact"] = True
        self.assertFalse(original_pick_score(events, trial)["held_clear"])

    def test_edge_pivot_keeps_a_fixed_rim_and_only_allows_shallow_deck_contact(self):
        from local_righting import dock_only, edge_pivot, match_deck_contact

        upright = Rotation.from_euler("z", 14., degrees=True)
        foot = np.array([.001, .0355, 0.])
        toward = np.array([0., -1., 0.])
        radius = .031
        edge = upright.inv().apply(radius * toward)
        for angle in (8., 6., 4., 2., 0.):
            pose = edge_pivot(foot, upright, toward, radius, angle)
            np.testing.assert_allclose(pose[:3, :3] @ edge + pose[:3, 3],
                                       foot + radius * toward - [0., 0., .00025], atol=1e-12)
        support = dict(obstacle="feed_level_dock_170", depth_m=.00025)
        self.assertTrue(dock_only([support]))
        self.assertFalse(dock_only([dict(support, depth_m=.0006)]))
        self.assertFalse(dock_only([support, dict(obstacle="cola_guide_left", depth_m=.0001)]))
        self.assertFalse(dock_only([]))

        class Deck:
            def contacts(self, pose):
                depth = .004 - pose[2, 3]
                return [dict(support, depth_m=depth)] if depth >= 0. else []

        adjusted, dz = match_deck_contact(Deck(), np.eye(4))
        self.assertAlmostEqual(dz, .00385, places=5)
        self.assertTrue(dock_only(Deck().contacts(adjusted)))

    def test_side_rest_requires_uninterrupted_deck_contact_in_the_front_band(self):
        from intermediate_support import score_side_rest, screen_side_rest
        from radial_pose import RadialProfile

        class OpenDeck:
            def contacts(self, pose):
                return ([dict(obstacle="feed_level_dock_170", depth_m=.033 - pose[2, 3])]
                        if pose[2, 3] <= .033 else [])

        model = RadialProfile(np.array([0., .115]), np.array([.033, .033]))
        result = screen_side_rest(OpenDeck(), model, (-.002, .002))
        self.assertEqual(result["status"], "static_candidates_found")
        pose = np.asarray(result["candidates"][0]["hover_pose_slot"])
        samples = [dict(pose_slot=pose.copy(), only_deck_contact=True) for _ in range(20)]
        self.assertEqual(score_side_rest(samples, model)["status"], "independent_side_rest_verified")
        samples[-1]["only_deck_contact"] = False
        self.assertEqual(score_side_rest(samples, model)["status"], "side_rest_not_verified")
        samples[-1]["only_deck_contact"] = True
        samples[-1]["pose_slot"][1, 3] += .04
        self.assertEqual(score_side_rest(samples, model)["status"], "side_rest_not_verified")


if __name__ == "__main__":
    unittest.main()
