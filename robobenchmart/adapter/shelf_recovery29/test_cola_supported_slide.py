import unittest
from types import SimpleNamespace

import numpy as np

from audit_direction_force import matched_summary
from cola_supported_slide import (MeasuredWristPath, MeasuredWristSlide, bias_aware_joint_paths, checked_tangent_delta,
                                  compensated_joint_goals, contiguous_depth_window, isolated_arm_stiffness,
                                  slide_directions, slide_hypotheses)
from recovery import Rejected


class SupportedSlideTest(unittest.TestCase):
    def test_stationary_depth_window_does_not_bridge_a_failed_contact(self):
        depth = np.linspace(-.001, .001, 11)
        valid = np.array([False, True, False, True, True, True, True, True, False, True, False])
        np.testing.assert_allclose(contiguous_depth_window(depth, valid), [-.0004, .0004])
        valid[5] = False
        self.assertIsNone(contiguous_depth_window(depth, valid))

    def test_staged_wrist_path_qualifies_a_measured_lead_and_enforces_the_same_corridor(self):
        tracker = MeasuredWristPath(-1., np.array([-.016, -.899, -.437]))
        self.assertTrue(np.all(tracker.points[:5, 1] == 0.))
        tracker.observe([-.00039, 0., 0.])
        self.assertFalse(tracker.lead_reached)
        tracker.observe([-.00041, -.00002, 0.])
        self.assertTrue(tracker.lead_reached)
        for point in tracker.points[1:]:
            _, error = tracker.project(point)
            self.assertLess(error, 1e-12)
        with self.assertRaisesRegex(Rejected, "lead-then-aisle corridor"):
            tracker.observe([-.000105, -.000288, 0.])
        self.assertFalse(tracker.lead_reached)
        with self.assertRaisesRegex(Rejected, "jaw axis"):
            MeasuredWristPath(-1., np.array([1., 0., 0.]))

    def test_low_skew_plan_requires_live_opposing_fingers_and_reduces_loading_projection(self):
        axis = np.array([.01, .91, -.414])
        axis /= np.linalg.norm(axis)
        left = dict(force_world_n=(.66 * axis).tolist(), force_n=.66, passes_grasp_check=True)
        right = dict(force_world_n=(-.69 * axis).tolist(), force_n=.69, passes_grasp_check=True)
        readings = dict(left=left, right=right)
        delta, evidence = checked_tangent_delta(np.eye(4), readings, -1.)
        self.assertAlmostEqual(np.linalg.norm(delta), .003)
        self.assertAlmostEqual(delta[1], -.003 * np.sin(np.deg2rad(15.)))
        self.assertLess(evidence["tangent_projection"], .45 * evidence["original_projection"])
        for invalid in (dict(left=left), dict(left=left, right=left),
                        dict(left=left, right=dict(right, force_world_n=[0., 0., 0.]))):
            with self.assertRaises(Rejected):
                checked_tangent_delta(np.eye(4), invalid, -1.)

    def test_matched_force_audit_uses_a_sample_and_keeps_left_and_right_separate(self):
        path = np.array([[0., .67, .68], [.00015, .50, .85], [.00016, .49, .86]])
        report = matched_summary(path, .000151)
        self.assertEqual(report["command"], 2)
        self.assertAlmostEqual(report["left_change_n"], -.17)
        self.assertAlmostEqual(report["right_change_n"], .17)
        self.assertAlmostEqual(report["total_change_n"], 0.)
        with self.assertRaisesRegex(ValueError, "common displacement"):
            matched_summary(path, .0003)

    def test_isolated_stiffness_preserves_drive_limit_and_restores_on_guard_stop(self):
        arm = ("shoulder_pan_joint", "shoulder_lift_joint", "upperarm_roll_joint", "elbow_flex_joint",
               "forearm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")

        class Joint:
            state = (1000., 100., 100., "force")

            def get_stiffness(self): return self.state[0]
            def get_damping(self): return self.state[1]
            def get_force_limit(self): return self.state[2]
            def get_drive_mode(self): return [self.state[3]]
            def set_drive_properties(self, *params): self.state = params

        hold = SimpleNamespace(labels=[None] * 4 + list(arm), joints={name: (i + 4, Joint()) for i, name in enumerate(arm)})
        audit = {}
        with self.assertRaisesRegex(Rejected, "guard stop"):
            with isolated_arm_stiffness(hold, audit):
                self.assertEqual(audit["applied"], [(3000., 100., 100., "force")] * 7)
                raise Rejected("guard stop")
        self.assertTrue(audit["restored"])
        self.assertTrue(all(item.state == (1000., 100., 100., "force") for _, item in hold.joints.values()))

    def test_bias_profile_keeps_common_start_and_covers_zero_to_original_tracking_error(self):
        nominal = np.zeros((17, 7))
        errors = np.linspace(0., .0007, 17)[:, None] * np.ones((1, 7))
        _, command, variants = tuple(bias_aware_joint_paths(nominal, errors))[-1]
        np.testing.assert_array_equal(command[0], nominal[0])
        np.testing.assert_allclose(variants[0], -errors)
        np.testing.assert_allclose(variants[1], -.5 * errors)
        np.testing.assert_allclose(variants[2], nominal)
        with self.assertRaisesRegex(Rejected, "2 mrad"):
            tuple(bias_aware_joint_paths(nominal, errors * 4))

    def test_bounded_bias_correction_has_the_right_sign_and_rejects_large_bias(self):
        goal = np.zeros(7)
        measured = np.r_[.0008, -.0005, np.zeros(5)]
        cases = dict(compensated_joint_goals(goal, measured))
        np.testing.assert_allclose(cases[.35], -.35 * measured)
        np.testing.assert_allclose(cases[1.], -measured)
        with self.assertRaisesRegex(Rejected, "1 mrad"):
            tuple(compensated_joint_goals(goal, 2. * measured))

    def test_wrist_gate_rejects_cross_track_and_requires_three_consecutive_endpoints(self):
        w = MeasuredWristSlide([.0012, 0., 0.])
        self.assertFalse(w.observe([.00003, -.00020, 0.]))
        self.assertFalse(w.observe([.00110, 0., 0.]))
        self.assertFalse(w.observe([.00100, 0., 0.]))
        self.assertFalse(w.observe([.00116, 0., 0.]))
        self.assertFalse(w.observe([.00113, 0., 0.]))
        self.assertTrue(w.observe([.00111, 0., 0.]))
        with self.assertRaisesRegex(Rejected, "corridor"):
            w.observe([.0012, .00026, 0.])

    def test_two_mm_feedback_requires_separate_checked_mode(self):
        with self.assertRaises(ValueError):
            MeasuredWristSlide([-.002, 0., 0.])
        w = MeasuredWristSlide([-.002, 0., 0.], reviewed_distance_m=.002)
        self.assertFalse(w.observe([-.0006, 0., 0.]))
        self.assertAlmostEqual(w.samples[-1]["along_m"], .0006)
        with self.assertRaisesRegex(Rejected, "corridor"):
            w.observe([-.00226, 0., 0.])
        third = MeasuredWristSlide([-.003, 0., 0.], reviewed_distance_m=.003)
        self.assertFalse(third.observe([-.001, 0., 0.]))
        with self.assertRaisesRegex(Rejected, "corridor"):
            third.observe([-.00326, 0., 0.])

    def test_zero_half_and_full_coupling_preserve_shelf_height_and_lateral_band(self):
        start = np.eye(4)
        witnesses = list(slide_hypotheses(start, [.0002, -.0006, .00009]))
        self.assertEqual(len(witnesses), 9)
        for fraction, shift, pose in witnesses:
            np.testing.assert_array_equal(pose[:3, :3], start[:3, :3])
            np.testing.assert_allclose(pose[:3, 3], [shift + fraction * .0002, -fraction * .0006, 0.])
        np.testing.assert_array_equal(start, np.eye(4))

    def test_axial_alternative_never_points_inward(self):
        held = np.eye(4)
        held[:3, 2] = [.6, .8, 0.]
        directions = list(slide_directions(held))
        self.assertEqual(len(directions), 2)
        np.testing.assert_allclose(directions[1][1], [-.6, -.8, 0.])

    def test_skip_identical_aisle_normal(self):
        held = np.eye(4)
        held[:3, 2] = [0., 1., 0.]
        self.assertEqual(len(list(slide_directions(held))), 1)

    def test_jaw_tangent_keeps_aisle_progress_without_opening_contact(self):
        axis = [.6, .8, 0.]
        row = dict(slide_directions(np.eye(4), axis))
        tangent = row["jaw_tangent_toward_aisle"]
        self.assertLess(tangent[1], -.15)
        self.assertAlmostEqual(tangent @ axis, 0.)
        self.assertAlmostEqual(np.linalg.norm(tangent), 1.)
