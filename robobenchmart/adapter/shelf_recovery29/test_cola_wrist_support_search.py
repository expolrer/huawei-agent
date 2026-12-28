import hashlib
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from cola_solver_comparison import admit_reviewed_open
from full_shelf_recipe_close96 import observed_palm_grasp_height
from cola_wrist_support_search import (checked_center_projection, checked_open_candidate, level_jaw_offset,
                                      measured_jaw_seed, read_open_candidate, recovery_proposals, rotated_tool,
                                     staged_wrist_route, wrist_connector, wrist_proposals)
from recovery import Rejected
from screen_supported_roll_arm96 import pad_and_arm_contacts


class WristSupportSearchTest(unittest.TestCase):
    def test_centered_entry_differs_from_reviewed_depth_only_in_shelf_x(self):
        tool = np.eye(4)
        _, _, source, _ = list(recovery_proposals(tool, tool, "entry_pad_depth"))[1]
        _, _, center, info = list(recovery_proposals(tool, tool, "entry_pad_depth_center"))[1]
        expected = source.copy()
        expected[0, 3] += .0006
        np.testing.assert_array_equal(expected, center)
        self.assertEqual(info["shelf_center_shift_m"], .0006)

    def test_centered_entry_rejects_incomplete_supported_rotation_proof(self):
        arm = dict(contact_proxy_m=0., checked_samples=579)
        row = dict(shelf_shift_m=.0006, status="new_center_static_bilateral", failed_shelf_x_m=[],
                   follow_rotation=dict(status="supported_follow_geometry_candidate", arm_sweep=arm))
        active = dict(arm_commands=0, closure_commands=0, rise=dict(prospective_centers=[row]))
        trial = dict(active_view=active, case="cola", slot=[2, 1, 1], impulse="cola_outer_edge")

        def read():
            raw = json.dumps(dict(aligned_stations_sha256="station", trials=[trial])).encode()
            return checked_center_projection(SimpleNamespace(read_bytes=lambda: raw), hashlib.sha256(raw).hexdigest(),
                                             "station")

        self.assertEqual(read()["shelf_shift_m"], .0006)
        arm["checked_samples"] -= 1
        with self.assertRaisesRegex(ValueError, "support-follow envelope"):
            read()

    def test_new_grasp_pad_radius_uses_fresh_palm_and_bottle_in_same_frame(self):
        shelf_to_plan = np.eye(4)
        shelf_to_plan[0, 3] = 1.2
        palm_in_shelf = np.eye(4)
        palm_in_shelf[2, 3] = .101
        fk = SimpleNamespace(compute_forward_kinematics=lambda _: None, get_link_pose=lambda _: SimpleNamespace(
            to_transformation_matrix=lambda: shelf_to_plan @ palm_in_shelf))
        check = SimpleNamespace(start=np.zeros(7), scene=SimpleNamespace(plan_from_slot=shelf_to_plan),
                                pp=SimpleNamespace(pinocchio_model=fk, move_group_link_id=7))
        self.assertAlmostEqual(observed_palm_grasp_height(check, np.eye(4), .2), .125)
        with self.assertRaisesRegex(Rejected, "outside"):
            observed_palm_grasp_height(check, np.eye(4), .1)

    def test_physical_open_admission_needs_audited_solver_and_safe_measured_start(self):
        env = SimpleNamespace(control_timestep=.05)
        guard = SimpleNamespace(env=env)
        route = np.full((8, 7), .001)
        start = np.zeros(7)
        with self.assertRaisesRegex(Rejected, "contact audit"):
            admit_reviewed_open(guard, start, route, proof="reviewed")
        guard.verified_cola_velocity_iteration_count = 4
        self.assertEqual(admit_reviewed_open(guard, start, route, proof="reviewed")["approach_commands"], 8)
        with self.assertRaisesRegex(Rejected, "measured start"):
            admit_reviewed_open(guard, start + .02, route, proof="reviewed")

    def test_open_handoff_requires_verified_full_dynamics_and_three_complete_sweeps(self):
        route = [[0.] * 7, [.001] * 7]
        sweeps = [dict(failure=None, sampled=12) for _ in range(3)]
        proof = dict(status="complete_open_only_route_checked", unscaled_arm_path_rad=route,
                     peak_speed_rad_s=.1, peak_acceleration_rad_s2=.2, command_count=6, speed_divisor=3, sweeps=sweeps)
        active = dict(source_replay={"archive": 1}, proposal_search="entry_pad_depth", arm_commands=0,
                      closure_commands=0, candidates=[dict(insert_command_mm=.45, full_open_only_proof=proof)])
        trial = dict(case="cola", slot=[2, 1, 1], impulse="cola_outer_edge", active_view=active)

        def read():
            raw = json.dumps(dict(aligned_stations_sha256="station", trials=[trial])).encode()
            return read_open_candidate(SimpleNamespace(read_bytes=lambda: raw), hashlib.sha256(raw).hexdigest(),
                                       {"archive": 1}, "station")

        self.assertEqual(read()["approach"]["arm_path_rad"], route)
        sweeps[1]["sampled"] -= 1
        with self.assertRaisesRegex(ValueError, "complete checked approach"):
            read()

    def test_open_route_slows_a_sharp_join_and_rechecks_entire_route(self):
        checker = SimpleNamespace(indices=np.arange(7), place=lambda *args: None,
                                  world=SimpleNamespace(check_collision=lambda: []))
        q = np.zeros(7)
        prefix = np.array([q, q + .014])
        tail = np.array([q - .008])
        proof = {}
        with patch("cola_wrist_support_search.require_arm_frames") as frames, patch(
                "cola_wrist_support_search.verify_sweep") as sweep:
            checked_open_candidate(checker, q, prefix, 1, tail, [np.eye(4)] * 3, .05, proof)
        self.assertGreater(proof["speed_divisor"], 3)
        self.assertLessEqual(proof["peak_acceleration_rad_s2"], 2.5)
        self.assertEqual(sweep.call_count, 3)
        self.assertEqual(len(frames.call_args.args[2]), proof["command_count"])
        np.testing.assert_allclose(sweep.call_args.args[2][-1], tail[-1], rtol=0., atol=1e-15)

    def test_insertion_compensation_reports_net_motion_along_the_tool_not_just_raw_command(self):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("x", 148., degrees=True).as_matrix()
        rows = list(recovery_proposals(np.eye(4), pose, "entry_pad_depth"))[1:]
        self.assertEqual(len(rows), 6)
        for _, angle, target, info in rows:
            self.assertEqual(angle, 4.)
            self.assertAlmostEqual(target[:3, 2] @ np.array(info["shelf_delta_mm"]),
                                   info["measured_axis_advance_mm"])
            self.assertGreater(info["measured_axis_advance_mm"], 0.)
        self.assertLess(rows[-1][-1]["measured_axis_advance_mm"], rows[-1][-1]["insert_command_mm"])

    def test_pad_audit_distinguishes_fingertip_contact_from_in_band_contact(self):
        tip = np.eye(4)
        tip[:3, 3] = [1., .2, .5]
        contacts = [
            SimpleNamespace(penetration_depth=.001, pos=np.array([1., .2, .528])),
            SimpleNamespace(penetration_depth=.001, pos=np.array([1., .2, .520])),
        ]
        event = SimpleNamespace(link_name1="target", link_name2="l_gripper_finger_link",
                                res=SimpleNamespace(get_contacts=lambda: contacts))
        checker = SimpleNamespace(place=lambda *args: None, label="target",
                                  world=SimpleNamespace(check_collision=lambda _: [event]))
        audit = []
        pads, penetration = pad_and_arm_contacts(checker, np.eye(4), None, tip, None, evidence=audit)
        self.assertEqual(pads, {"l_gripper_finger_link"})
        self.assertEqual(penetration, .001)
        self.assertEqual([row["in_pad_axial_band"] for row in audit], [False, True])
        np.testing.assert_allclose([row["palm_xyz_m"][2] for row in audit], [.028, .020])

    def test_centering_translates_along_rotated_jaw_axis_without_additional_rotation(self):
        pose = np.eye(4)
        package = np.eye(4)
        for kind, limit, pitch, height in (("entry_center", 3., 4., 3.5), ("support_center", .6, 0., 0.)):
            trials = list(recovery_proposals(package, pose, kind))[1:]
            self.assertEqual(len(trials), 6)
            center = pose[:3, 3] + .024 * pose[:3, 2]
            mid = rotated_tool(pose, center, pose[:3, 0], pitch)
            mid[2, 3] += .001 * height
            shifts = []
            for _, angle, goal, evidence in trials:
                self.assertEqual(angle, pitch)
                shifts.append(evidence["jaw_axis_shift_mm"])
                np.testing.assert_array_equal(goal[:3, :3], mid[:3, :3])
                np.testing.assert_allclose(goal[:3, 3] - mid[:3, 3], .001 * shifts[-1] * goal[:3, 1])
            self.assertAlmostEqual(max(map(abs, shifts)), limit)
            self.assertEqual(set(shifts), {-s for s in shifts})

    def test_level_centering_retains_floor_clearance_and_full_jaw_projection(self):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("x", -33., degrees=True).as_matrix()
        pad = pose[:3, 3] + .024 * pose[:3, 2]
        nominal = rotated_tool(pose, pad, pose[:3, 0], 4.)
        trials = list(recovery_proposals(np.eye(4), pose, "entry_center_level"))[1:]
        self.assertEqual(len(trials), 6)
        for _, _, target, details in trials:
            offset = target[:3, 3] - nominal[:3, 3] - [0., 0., .001 * details["shelf_up_mm"]]
            self.assertAlmostEqual(offset[2], 0.)
            self.assertAlmostEqual(offset @ target[:3, 1], .001 * details["jaw_axis_shift_mm"])
        with self.assertRaisesRegex(Rejected, "too steep"):
            level_jaw_offset(np.array([0., 0., 1.]), .002)

    def test_band_and_clearance_offsets_consume_only_their_geometric_budget(self):
        tip = np.eye(4)
        axis = Rotation.from_euler("y", 90., degrees=True).as_matrix()
        package = tip.copy()
        package[:3, :3] = axis
        bands = list(recovery_proposals(package, tip, "support_band"))
        self.assertEqual(len(bands), 7)
        for _, _, goal, params in bands[1:]:
            np.testing.assert_array_equal(goal[:3, :3], tip[:3, :3])
            np.testing.assert_allclose(goal[:3, 3], .001 * params["axis_shift_mm"] * axis[:, 2])
        clearance = list(recovery_proposals(package, tip, "entry_clearance"))
        self.assertEqual(len(clearance), 13)
        for _, _, goal, params in clearance[1:]:
            offset = goal[:3, 3] + .024 * goal[:3, 2] - .024 * tip[:3, 2]
            np.testing.assert_allclose(offset, [.0, -.001 * params["shelf_out_mm"],
                                               .001 * params["shelf_up_mm"]], atol=1e-12)
        refine = list(recovery_proposals(package, tip, "entry_clearance_refine"))[1:]
        self.assertEqual([(angle, params["shelf_up_mm"]) for _, angle, _, params in refine],
                         [(4., 3.5), (4., 4.5), (4., 6.)])

    def test_pitch_preserves_contact_center(self):
        tool = np.eye(4)
        tool[:3, :3] = Rotation.from_euler("x", -55., degrees=True).as_matrix()
        tool[:3, 3] = [-.2, -.22, .62]
        center = tool[:3, 3] + .024 * tool[:3, 2]
        out = rotated_tool(tool, center, tool[:3, 0], 12.)
        np.testing.assert_allclose(out[:3, 3] + .024 * out[:3, 2], center, atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(out[:3, :3]), 1., places=12)
        choices = list(wrist_proposals(np.eye(4), tool))
        self.assertEqual(len(choices), 17)
        self.assertEqual(choices[0][0], "original")
        np.testing.assert_array_equal(choices[0][2], tool)

    def test_connector_rejects_a_pose_that_cannot_be_joined(self):
        target = np.eye(4)
        target[0, 3] = .004
        limits = np.tile([-1., 1.], (7, 1))
        with patch("cola_wrist_support_search.fit_local_bypass_pose", return_value=(np.zeros(7), .0005, .1)):
            with self.assertRaisesRegex(Rejected, "leaves the short connector"):
                wrist_connector(lambda _: np.eye(4), np.zeros(7), target, limits)

    def test_measured_jaw_seed_rejects_another_proven_approach(self):
        g = dict(source_replay={"commands": 360}, held_confirmed=True, encoder_closure={"latched": True},
                 closure_contact_trace=[{"measured_jaws_m": [.03865, .03856]}])
        trial = dict(case="cola", slot=[2, 1, 1], active_view=g)
        data = json.dumps({"trials": [trial]}).encode()
        path = SimpleNamespace(read_bytes=lambda: data)
        digest = hashlib.sha256(data).hexdigest()
        np.testing.assert_allclose(measured_jaw_seed(path, digest, {"commands": 360}), [.03865, .03856])
        with self.assertRaisesRegex(ValueError, "reviewed replay"):
            measured_jaw_seed(path, digest, {"commands": 951})
        with self.assertRaisesRegex(ValueError, "stationary trim"):
            measured_jaw_seed(path, digest, {"commands": 360}, after_trim=True)

    def test_staged_entry_turns_only_at_a_clear_archived_pose(self):
        qpath = np.zeros((4, 7))
        qpath[:, 1] = [-.14, -.09, -.003, .01]
        goal = np.eye(4)
        goal[1, 3] = .012
        goal[:3, :3] = Rotation.from_euler("z", 8., degrees=True).as_matrix()
        targets = []

        def tip(q):
            pose = np.eye(4)
            pose[:3, 3] = q[:3]
            return pose

        def connector(_, start, desired, limits):
            targets.append(desired.copy())
            q = start.copy()
            q[:3] = desired[:3, 3]
            return q[None]

        evidence = {}
        with patch("cola_wrist_support_search.wrist_connector", side_effect=connector):
            index, route = staged_wrist_route(tip, qpath, None, np.eye(4), goal, 0., evidence)
        self.assertEqual(index, 1)
        self.assertTrue(evidence["pad_y_m"] < -.005)
        self.assertEqual(evidence["entry_segments"], 3)
        np.testing.assert_array_equal(targets[-1], goal)
        np.testing.assert_allclose(route[-1, :3], goal[:3, 3])
        self.assertTrue(all(np.linalg.norm(b[:3, 3] - a[:3, 3]) <= .035
                            for a, b in zip(targets, targets[1:])))


if __name__ == "__main__":
    unittest.main()
