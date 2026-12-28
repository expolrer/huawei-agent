import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_axial_pusher29 import ContactGateRejected, check_touch
from cherry_visual_retarget29 import (aisle_wrist_proposals, measured_cap, measured_center_targets, oblique_contact_prefix,
                                      oblique_wrist_proposals, stable_ik_goals, tap_proposals, tip_pose_segment)
from recovery import Rejected


class CherryVisualRetargetTests(unittest.TestCase):
    def setUp(self):
        side = np.linspace(-.015, .015, 7)
        xy = np.array([(x, y) for x in side for y in side])
        self.points = np.column_stack((xy, .115 + .00045 + .004 * xy[:, 0]))

    def test_measured_plane_preserves_signed_visible_end_and_rejects_stale_shift(self):
        face, normal, support, evidence = measured_cap(self.points, np.array([0., 0., .24]), np.eye(4),
                                                       .115, .033, 1)
        self.assertAlmostEqual(face[2], .11545, places=5)
        self.assertGreater(normal[2], .999)
        self.assertGreater(len(support), 12)
        self.assertLess(evidence["plane"]["residual_p90_m"], .0001)
        with self.assertRaises(Rejected):
            measured_cap(self.points + [0., 0., .002], np.array([0., 0., .24]), np.eye(4), .115, .033, 1)

    def test_visual_tap_has_observed_inner_aim_and_bounded_adjustment(self):
        face, normal, support, _ = measured_cap(self.points, np.array([0., 0., .24]), np.eye(4), .115, .033, 1)
        tip, forward = np.array([.004, 0., .125]), np.array([.4, 0., -np.sqrt(.84)])
        candidates = list(tap_proposals(tip, forward, face, normal, support, .033))
        self.assertTrue(candidates)
        for item in candidates:
            self.assertLess(item["direction"] @ normal, -.55)
            self.assertLessEqual(np.linalg.norm(item["tangent"]), .008)
            np.testing.assert_allclose(tip + item["tangent"] + item["travel"] * item["direction"], item["aim"],
                                       atol=1e-12)
            self.assertLessEqual(np.linalg.norm(item["aim"] - face), .65 * .033)

    def test_tip_contact_on_the_rim_is_rejected_even_when_shallow(self):
        palm_from_plan = np.eye(4)
        palm_from_plan[2, 3] = .031 - .115
        contact = SimpleNamespace(pos=[.031, 0., .115], penetration_depth=.0002, normal=[0., 0., 1.])
        collision = SimpleNamespace(link_name1="can", link_name2="finger",
                                    res=SimpleNamespace(get_contacts=lambda: [contact]))
        args = ([collision], "can", "finger", palm_from_plan, np.array([0., 0., -1.]))
        self.assertEqual(check_touch(*args), [.0002])
        with self.assertRaisesRegex(Rejected, "outside the end disk"):
            check_touch(*args, cap=(np.array([0., 0., .115]), np.array([0., 0., 1.]), .033))

    def test_shallow_misaligned_witness_retains_the_cap_coordinates_and_normal(self):
        point = np.array([.020, 0., .115])
        palm_from_plan = np.eye(4)
        palm_from_plan[2, 3] = .031 - .115
        contact = SimpleNamespace(pos=point, penetration_depth=.00027, normal=[1., 0., 0.])
        collision = SimpleNamespace(link_name1="can", link_name2="finger",
                                    res=SimpleNamespace(get_contacts=lambda: [contact]))
        with self.assertRaises(ContactGateRejected) as caught:
            check_touch([collision], "can", "finger", palm_from_plan, np.array([0., 0., -1.]),
                        cap=(np.array([0., 0., .115]), np.array([0., 0., 1.]), .033))
        witness = caught.exception.witness
        self.assertAlmostEqual(witness["cap_radius_m"], .020)
        self.assertEqual(witness["cap_normal_alignment"], 0.)
        self.assertEqual(witness["normal_plan"], [1., 0., 0.])

    def test_aisle_targets_use_front_observations_and_retract_before_rotation(self):
        face = np.zeros(3)
        tip = np.array([.012, -.021, .006])
        axes = Rotation.from_euler("y", -65., degrees=True).as_matrix()
        support = np.array([[0., -.021, .005], [0., -.018, .006], [0., -.016, .005]])
        rows = list(aisle_wrist_proposals(tip, axes, face, np.array([1., 0., 0.]), support, .033))
        self.assertTrue(rows)
        for row in rows:
            self.assertTrue(any(np.array_equal(row["aim"], point) for point in support[:2]))
            np.testing.assert_allclose(row["retreat_tip"] - tip, [0., -.005, 0.])
            np.testing.assert_allclose(row["orientation"][:, 2], row["direction"], atol=1e-12)
            np.testing.assert_allclose(row["precontact_tip"] + row["travel"] * row["direction"], row["aim"], atol=1e-12)

    def test_rotation_segment_keeps_working_tip_stationary(self):
        def fk(_, q):
            p = np.eye(4)
            p[:3, :3] = Rotation.from_rotvec(q[3:6]).as_matrix()
            p[:3, 3] = q[:3]
            return p

        def solve(checker, xyz, *, joint_step_max, delta_rotation):
            previous = Rotation.from_rotvec(checker.start[3:6])
            angles = (Rotation.from_rotvec(delta_rotation) * previous).as_rotvec() - checker.start[3:6]
            return np.r_[xyz, angles, 0.]

        local = np.array([0., .055, .031])
        initial = np.zeros(7)
        checker = SimpleNamespace(start=initial.copy(), indices=np.arange(7))
        goal = Rotation.from_euler("z", 5., degrees=True).as_matrix()
        with patch("cherry_visual_retarget29.palm_matrix", side_effect=fk), \
                patch("cherry_visual_retarget29.solve_palm_translation", side_effect=solve):
            poses = list(tip_pose_segment(checker, initial, local, goal, local, np.tile([-1., 1.], (7, 1))))
        self.assertTrue(poses)
        for q in poses:
            m = fk(None, q)
            np.testing.assert_allclose(m[:3, :3] @ local + m[:3, 3], local, atol=1e-10)

    def test_alternate_ik_keeps_locked_joints_and_distinct_arm_branches(self):
        start = np.zeros(8)
        joints = np.arange(7)
        limits = np.tile([-1., 1.], (7, 1))
        locked = start.copy()
        locked[-1] = .02
        nearby = start.copy()
        nearby[3] = .02
        far = start.copy()
        far[3] = -.4
        invalid = start.copy()
        invalid[3] = 1.2
        found = stable_ik_goals([locked, nearby, invalid, far, start], start, joints, limits)
        np.testing.assert_array_equal(found, [start, far])

    def test_oblique_wrist_does_not_have_to_follow_the_drive_direction(self):
        axes = Rotation.from_euler("y", -65., degrees=True).as_matrix()
        support = np.array([[0., -.021, .005], [0., -.018, .006], [0., -.016, .005]])
        rows = list(oblique_wrist_proposals(np.array([.012, -.021, .006]), axes, np.zeros(3),
                                            np.array([1., 0., 0.]), support, .033))
        self.assertTrue(rows)
        for row in rows:
            palm_z, drive = row["orientation"][:, 2], row["direction"]
            self.assertTrue(30. <= row["wrist_yaw_deg"] <= 40.)
            self.assertGreater(-drive[0], -palm_z[0])
            self.assertLess(palm_z @ drive, .99999)
            np.testing.assert_allclose(row["precontact_tip"] + row["travel"] * drive, row["aim"], atol=1e-12)

    def test_blocked_nominal_touch_skips_searching_the_connector(self):
        q = np.zeros(8)
        c = SimpleNamespace(indices=np.arange(7))
        entry = {}
        with patch("cherry_visual_retarget29.wrist_ik_goals", return_value=[q]), \
                patch("cherry_visual_retarget29.translated_prefix", return_value=[q]), \
                patch("cherry_visual_retarget29.first_touches", side_effect=Rejected("rim")), \
                patch("cherry_visual_retarget29.connected_wrist_branch") as connector:
            with self.assertRaisesRegex(Rejected, "nominal contact and connector"):
                oblique_contact_prefix(c, np.eye(4), q, np.zeros(3), np.eye(3), np.zeros(3), None, entry,
                                       direction=np.array([-1., 0., 0.]), travel=.014,
                                       request=None, cap_geometry=(.115, .033, 1))
        connector.assert_not_called()
        self.assertEqual(entry["contact_first_branches"][0]["reason"], "rim")

    def test_center_target_selection_excludes_unmeasured_points_and_the_rim(self):
        points = np.array([[0., -.021, .003], [0., -.008, .007], [0., -.007, .006],
                           [0., -.005, -.003], [0., -.004, -.016]])
        selected = measured_center_targets(np.zeros(3), points, .0325)
        np.testing.assert_array_equal(selected, points[[1, 3]])
