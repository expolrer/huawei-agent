import hashlib
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_body_support29 import ideal_support_set
from cola_underbody_support import (aperture_starts, checked_wrist_seed, clearance_wrist_ik_goals, dry_cap_position_grid,
                                    free_wrist_ik_goals, palm_depth_margin, palm_post_margin,
                                    upward_proposals, upward_witness)
from radial_pose import RadialProfile
from short_bottle_leverage import above_deck_pair_envelope, as_transported_pair


class ColaUnderbodySupportTest(unittest.TestCase):
    def test_aperture_admission_checks_intermediate_widths_for_each_pose(self):
        seen = []
        checker = SimpleNamespace(jaws=[1, 2])
        checker.place = lambda body, q: seen.append((body, q.copy()))
        checker.world = SimpleNamespace(check_collision=lambda: [])
        q = np.array([.31, .044, .044])
        accepted, reports = aperture_starts(checker, q, ("nominal", "shifted"),
                                            np.array([[.02, .05], [.02, .05]]), (-.001, .008))
        self.assertEqual([r["status"] for r in reports],
                         ["stationary_aperture_geometry_checked", "outside_mechanical_limits"])
        self.assertEqual(len(accepted), 1)
        self.assertEqual([body for body, _ in seen], ["nominal"] * 3 + ["shifted"] * 3)
        np.testing.assert_allclose(seen[1][1], [.31, .0435, .0435])

    def test_exterior_clearance_uses_full_palm_extent_and_fixture_boxes(self):
        palm = np.eye(4)
        palm[1, 3] = -.035
        hull = np.array([[-.005, -.010, 0.], [.005, .030, .010]])
        fixtures = ((np.array([-.020, -.010, -.02]), np.array([.020, .020, .02])),)
        self.assertAlmostEqual(palm_depth_margin(np.eye(4), palm, hull, 0.), .005)
        self.assertAlmostEqual(palm_post_margin(np.eye(4), palm, hull, fixtures), -.005)
        palm[0, 3] = .030
        self.assertAlmostEqual(palm_post_margin(np.eye(4), palm, hull, fixtures), .005)

    def setUp(self):
        self.model = RadialProfile(np.array([0., .04, .18, .22, .25, .275]),
                                   np.array([.03, .038, .038, .027, .015, .015]))
        self.pose = np.eye(4)
        self.pose[:3, :3] = Rotation.from_euler("y", -90., degrees=True).as_matrix()
        self.pose[2, 3] = .038
        self.supports = ideal_support_set(self.pose, self.model.support_points(96))

    def test_candidates_target_disjoint_body_and_shoulder_regions(self):
        for band, bounds in (("body", (.68, .82)), ("shoulder", (.86, .94))):
            candidates = list(upward_proposals(self.pose, self.model, self.supports, band))
            self.assertTrue(candidates)
            for proposal in candidates:
                self.assertGreaterEqual(proposal["drive"][2], .50)
                self.assertGreaterEqual(proposal["predicted_righting_lever_m"], .09)
                self.assertLessEqual(bounds[0], proposal["axial_fraction"])
                self.assertLessEqual(proposal["axial_fraction"], bounds[1])
                self.assertAlmostEqual(np.linalg.det(proposal["orientation"]), 1., places=9)
                np.testing.assert_allclose(proposal["precontact"] + .008 * proposal["drive"], proposal["aim"])

    def test_real_witness_requires_upward_direction_and_tip_contact(self):
        normal = np.array([0., 0., 1.])
        drive = normal.copy()
        point = self.pose[:3, 3] + np.array([-.24, 0., -.02])
        local = np.array([0., 0., .030])
        pair = dict(pose=self.pose, drive=drive, supports=self.supports, height=.275, fraction=.24 / .275)
        self.assertTrue(upward_witness(point, normal, .0003, local, **pair)["accepted"])
        self.assertTrue(upward_witness(point, -normal, .0003, local, **pair)["accepted"])
        self.assertFalse(upward_witness(point, np.array([0., 1., 0.]), .0003, local, **pair)["accepted"])
        self.assertFalse(upward_witness(point, normal, .0007, local, **pair)["accepted"])
        self.assertFalse(upward_witness(point, normal, .0003, np.zeros(3), **pair)["accepted"])

    def test_measured_stance_changes_wrist_only(self):
        reference = Rotation.from_euler("x", 60., degrees=True).as_matrix()
        ordinary = next(upward_proposals(self.pose, self.model, self.supports, "shoulder"))
        fitted = next(upward_proposals(self.pose, self.model, self.supports, "shoulder",
                                       wrist_reference=reference))
        np.testing.assert_array_equal(ordinary["aim"], fitted["aim"])
        np.testing.assert_array_equal(ordinary["drive"], fitted["drive"])
        np.testing.assert_allclose(fitted["orientation"], reference)

    def test_aisle_approach_preserves_the_intended_contact_and_force_direction(self):
        ordinary = next(upward_proposals(self.pose, self.model, self.supports, "shoulder", free_wrist=True))
        aisle = next(upward_proposals(self.pose, self.model, self.supports, "shoulder", free_wrist=True,
                                     approach_from_aisle=True))
        np.testing.assert_array_equal(ordinary["aim"], aisle["aim"])
        np.testing.assert_array_equal(ordinary["drive"], aisle["drive"])
        np.testing.assert_allclose(aisle["precontact"] - aisle["aim"], [0., -.010, -.002])

    def test_overhead_torque_envelope_keeps_drive_limits_and_reports_only_a_bound(self):
        hull = self.model.support_points(72)
        center = self.pose[:3, 3] + .5 * self.model.z[-1] * self.pose[:3, 2]
        result = above_deck_pair_envelope(self.pose, self.model, hull, center, [0., 0., -3.], 0.,
                                          include_candidates=True)
        self.assertGreater(result["proposed_pairs"], 0)
        self.assertTrue(result["geometry_bound_only"])
        self.assertEqual(result["force_cap_per_finger_n"], 1.5)
        self.assertEqual(result["arm_commands"], 0)
        counts = result["conditionally_balancing_pairs"]
        self.assertEqual(counts, sorted(counts))
        moderate = result["moderate_friction_pairs"]
        self.assertEqual(len(moderate), counts[1])
        self.assertEqual([r["slack_nm"] for r in moderate], sorted((r["slack_nm"] for r in moderate), reverse=True))
        for row in result["strongest"]:
            self.assertTrue(all(p[2] >= .012 for p in row["points_shelf_m"]))

    def test_pair_contact_points_rebase_as_object_points(self):
        reference = np.eye(4)
        reference[:3, 3] = [.1, .4, .9]
        observed = reference.copy()
        observed[:3, :3] = Rotation.from_euler("z", 90., degrees=True).as_matrix()
        observed[:3, 3] += [.02, .03, .04]
        points = np.array([[.1, .38, .93], [.1, .42, .93]])
        shift = as_transported_pair(points, reference, observed)
        np.testing.assert_allclose(shift[:, 1], [observed[1, 3]] * 2)
        np.testing.assert_allclose(shift.mean(axis=0) - observed[:3, 3], [0., 0., .03], atol=1e-15)
        self.assertAlmostEqual(float(np.linalg.norm(shift[0] - shift[1])), .04)

    def test_opposite_flank_uses_a_distinct_contact_and_no_aisle_shortcut(self):
        ordinary = next(upward_proposals(self.pose, self.model, self.supports, "shoulder", free_wrist=True))
        other = next(upward_proposals(self.pose, self.model, self.supports, "shoulder",
                                      free_wrist=True, opposite_flank=True))
        self.assertGreater(abs(ordinary["aim"][1] - other["aim"][1]), .005)
        self.assertGreater(other["drive"][2], .5)
        self.assertGreaterEqual(other["predicted_righting_lever_m"], .09)
        np.testing.assert_allclose(other["precontact"] + .006 * other["drive"], other["aim"])

    def test_cap_relocation_grid_checks_full_supported_sweep_before_trying_an_arm(self):
        checker = SimpleNamespace(scene=None, start=np.zeros(9), place=lambda *args: None)
        cell = SimpleNamespace(x_min=-.5, x_max=.5, front=-.2, back=.4, floor=0.)
        surface = self.model.support_points(96)
        with (patch("cola_supported_pivot.collision_support_points", return_value=surface),
              patch("cola_supported_pivot.check_payload_path", return_value=False) as payload,
              patch("cola_underbody_support.clearance_wrist_ik_goals") as arm):
            result = dry_cap_position_grid(checker, self.pose, self.model, cell, [], None)
        self.assertEqual(len(result["candidates"]), 16)
        self.assertEqual(result["arm_commands"], 0)
        self.assertTrue(all(r["status"] == "payload_not_admitted" for r in result["candidates"]))
        arm.assert_not_called()
        for check in payload.call_args_list:
            sweep = check.args[2]
            np.testing.assert_array_equal(sweep[0], self.pose)
            self.assertLessEqual(np.linalg.norm(np.diff(sweep[:, :3, 3], axis=0), axis=1).max(), .0005 + 1e-12)
            self.assertTrue(check.kwargs["deck_plane_uncertainty"])

    def test_post_bypass_grid_completes_the_lateral_leg_before_aperture_crossing(self):
        checker = SimpleNamespace(scene=None, start=np.zeros(9), place=lambda *args: None)
        cell = SimpleNamespace(x_min=-.5, x_max=.5, front=-.2, back=.4, floor=0.)
        with (patch("cola_supported_pivot.collision_support_points", return_value=self.model.support_points(96)),
              patch("cola_supported_pivot.check_payload_path", return_value=False) as payload):
            result = dry_cap_position_grid(checker, self.pose, self.model, cell, [], None, post_bypass=True)
        self.assertEqual(len(result["candidates"]), 9)
        self.assertTrue(result["lateral_first"])
        for check in payload.call_args_list:
            shifts = check.args[2][:, :3, 3] - self.pose[:3, 3]
            first_aisle = np.flatnonzero(shifts[:, 1] < 0.)[0]
            np.testing.assert_allclose(shifts[first_aisle - 1:, 0], shifts[-1, 0])
            self.assertLessEqual(np.linalg.norm(np.diff(shifts, axis=0), axis=1).max(), .0005 + 1e-12)

    def test_archive_uses_latest_open_pose_not_a_closed_gripper_sample(self):
        active = dict(approach_commands=959, held_confirmed=True, encoder_closure={"latched": True})
        report = dict(aligned_stations_sha256="station", trials=[dict(case="cola", slot=[2, 1, 1],
                       impulse="cola_outer_edge", active_view=active)])
        trace = dict(audit_errors=[], rows=[
            dict(command=step, substep=tick, palm_shelf=np.eye(4).tolist(), measured_joints=[joint] * 13)
            for step, tick, joint in ((959, 4, .1), (959, 5, .2), (960, 6, .3))
        ])

        def archive(doc):
            raw = json.dumps(doc).encode()
            return SimpleNamespace(read_bytes=lambda: raw), hashlib.sha256(raw).hexdigest()

        ref = checked_wrist_seed(*archive(trace), *archive(report), "station")
        np.testing.assert_array_equal(ref["arm"], [.2] * 7)
        with self.assertRaisesRegex(ValueError, "this measured station"):
            checked_wrist_seed(*archive(trace), *archive(report), "different")

    def test_tip_reach_in_collision_is_not_admitted(self):
        def palm(_, q):
            pose = np.eye(4)
            pose[:3, 3] = q[:3]
            return pose

        hit = SimpleNamespace(link_name1="finger", link_name2="shelf")
        checker = SimpleNamespace(indices=np.arange(7), place=lambda *args: None,
                                  world=SimpleNamespace(check_collision=lambda: [hit]))
        row = {}
        with patch("cola_underbody_support.palm_matrix", side_effect=palm):
            q = free_wrist_ik_goals(checker, np.eye(4), np.zeros(9), np.array([.02, .04, 0.]),
                                  np.zeros(3), np.tile([-1., 1.], (7, 1)), row)
        self.assertEqual(q, [])
        self.assertTrue(all(c["status"] == "tip_reachable_in_collision" for c in row["tip_only_ik_attempts"]))

    def test_clearance_solver_rejects_reachable_fingertip_when_the_palm_collides(self):
        def palm(_, q):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler("x", -160., degrees=True).as_matrix()
            pose[:3, 3] = q[:3]
            return pose

        hit = SimpleNamespace(link_name1="palm", link_name2="shelf")
        checker = SimpleNamespace(indices=np.arange(7), place=lambda *args: None,
                                  scene=SimpleNamespace(plan_from_slot=np.eye(4)),
                                  world=SimpleNamespace(check_collision=lambda: [hit]))
        row = {}
        with patch("cola_underbody_support.palm_matrix", side_effect=palm):
            goals = clearance_wrist_ik_goals(checker, np.eye(4), np.zeros(9), np.array([.02, .04, 0.]),
                                             np.array([0., 0., .04]), np.tile([-2., 2.], (7, 1)), row)
        self.assertFalse(goals)
        self.assertEqual(len(row["clearance_wrist_attempts"]), 18)
        self.assertTrue(all(c["status"] == "stand_off_reachable_in_collision"
                            and c["collision_pairs"] == [["palm", "shelf"]]
                            for c in row["clearance_wrist_attempts"]))


if __name__ == "__main__":
    unittest.main()
