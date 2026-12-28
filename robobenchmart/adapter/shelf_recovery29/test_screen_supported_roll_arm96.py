from types import SimpleNamespace
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from recovery import Rejected
from screen_reverse_jaw_roll96 import (continue_roll_from_detour, detour_inboard, eligible_release_waypoints,
                                       extend_lateral_prefix, load_candidates, reseat_before_open, steer_about_deck_support,
                                       turn_about_can_axis)
from screen_supported_roll_arm96 import check_support_envelope, common_closed_jaws, front_setback, lateral_pose_variant


class RollArmScreenTest(unittest.TestCase):
    def test_inboard_detour_starts_by_clearing_sideways_without_lifting(self):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("x", 16., degrees=True).as_matrix()
        pose[:3, 3] = [.5, -.2, .6]
        path = detour_inboard(pose, -.008, .0065)
        np.testing.assert_array_equal(path[0], pose)
        np.testing.assert_allclose(path[:, :3, :3], np.repeat(pose[None, :3, :3], len(path), axis=0))
        np.testing.assert_allclose(path[-1, :3, 3] - pose[:3, 3], [-.008, .0065, 0.])
        first_inward = np.flatnonzero(path[:, 1, 3] > pose[1, 3])[0]
        self.assertLess(path[first_inward, 0, 3] - pose[0, 3], -.005)
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(path[:, :3, 3], axis=0), axis=1)), .0005)

    def test_continued_roll_uses_only_the_checked_detour_prefix(self):
        start = np.eye(4)
        start[:3, :3] = Rotation.from_euler("y", 17., degrees=True).as_matrix()
        detour = detour_inboard(start, .008, .0065)
        checker = SimpleNamespace(indices=np.arange(7))
        carry = dict(checked_waypoints=45, arm_path_rad=[[i * .001] * 7 for i in range(45)])

        def roll(_checker, _initial, path, *_args, **kwargs):
            np.testing.assert_allclose(path[0], detour[44])
            np.testing.assert_allclose(kwargs["resume_arm"], carry["arm_path_rad"][44])
            return dict(checked_waypoints=1, arm_path_rad=[kwargs["resume_arm"]])

        with patch("screen_reverse_jaw_roll96.supported_poses", side_effect=lambda pose, *_a, **_kw: [(pose, None)]), \
             patch("screen_reverse_jaw_roll96.roll_arm_path", side_effect=roll), \
             patch("screen_reverse_jaw_roll96.preview_supported_release", return_value=dict(status="roll_release_geometry_checked")):
            trials, (poses, commands) = continue_roll_from_detour(checker, start, detour, carry, np.zeros(9),
                                                                  None, (0., None, None), .115, [0., 0.])
        np.testing.assert_allclose(poses, detour[:45])
        self.assertEqual(commands, carry["arm_path_rad"])
        self.assertEqual(trials[0]["detour_index"], 44)

    def test_release_window_uses_only_near_upright_checked_prefix(self):
        path = np.repeat(np.eye(4)[None], 7, axis=0)
        path[:, :3, :3] = Rotation.from_euler("y", [50., 23., 19., 16., 11., 9., 7.], degrees=True).as_matrix()
        self.assertEqual(eligible_release_waypoints(path, 4), [3])
        self.assertEqual(eligible_release_waypoints(path, 4, scan_window=True), [3, 2])
        self.assertEqual(eligible_release_waypoints(path, 0, scan_window=True), [])
        self.assertEqual(eligible_release_waypoints(path, 7, scan_window=True), [5, 4, 3, 2])

    def test_deck_steering_preserves_tilt_support_and_initial_grasp(self):
        path = np.repeat(np.eye(4)[None], 3, axis=0)
        path[:, :3, :3] = Rotation.from_euler("y", [80., 50., 20.], degrees=True).as_matrix()
        path[:, :3, 3] = [.45, -.31, .52]
        skin = np.array([[.03, 0., 0.], [-.03, 0., 0.], [0., .03, .12]])
        steered = steer_about_deck_support(path, skin, 8.)
        np.testing.assert_allclose(steered[0], path[0])
        np.testing.assert_allclose(steered[:, 2], path[:, 2])
        for original, new in zip(path[1:], steered[1:]):
            np.testing.assert_allclose(new[:3, :3] @ skin[0] + new[:3, 3],
                                       original[:3, :3] @ skin[0] + original[:3, 3], atol=1e-12)
        self.assertFalse(np.allclose(steered[-1], path[-1]))

    def test_can_clocking_preserves_axis_center_and_initial_grasp(self):
        path = np.repeat(np.eye(4)[None], 4, axis=0)
        path[:, :3, :3] = Rotation.from_euler("y", [88., 70., 50., 32.], degrees=True).as_matrix()
        path[:, 1, 3] = np.linspace(-.22, -.21, 4)
        twisted = turn_about_can_axis(path, -12.)
        np.testing.assert_allclose(twisted[:, :3, 2], path[:, :3, 2])
        np.testing.assert_allclose(twisted[:, :3, 3], path[:, :3, 3])
        np.testing.assert_allclose(twisted[:2], path[:2])
        np.testing.assert_allclose(path[-1, :3, :3].T @ twisted[-1, :3, :3],
                                   Rotation.from_euler("z", -12., degrees=True).as_matrix(), atol=1e-12)

    def test_reseat_replays_from_verified_prefix_and_preserves_pose(self):
        path = np.repeat(np.eye(4)[None], 6, axis=0)
        path[:, :3, :3] = Rotation.from_euler("y", [20., 19., 18., 17., 16., 15.], degrees=True).as_matrix()
        arm = [[.001 * i] * 7 for i in range(6)]
        checked = dict(checked_waypoints=len(path), arm_path_rad=arm)
        checker = SimpleNamespace(indices=np.arange(7))

        def roll(_checker, _initial, straight, _closed, *_a, **kw):
            np.testing.assert_allclose(kw["resume_arm"], arm[-1])
            np.testing.assert_allclose(straight[0], path[-1])
            np.testing.assert_allclose(straight[-1, :3, 3] - straight[0, :3, 3], [0., .001, 0.])
            return dict(status="roll_arm_geometry_checked", arm_path_rad=[arm[-1]] * len(straight))

        with patch("screen_reverse_jaw_roll96.roll_arm_path", side_effect=roll), patch(
                "screen_reverse_jaw_roll96.preview_supported_release", return_value=dict(status="roll_release_geometry_checked")):
            detail, ok = reseat_before_open(checker, np.eye(4), path, checked, np.zeros(9), None, None, .115, [0., 0.])
        self.assertTrue(ok)
        np.testing.assert_allclose(detail[0]["payload_path_shelf"][:6], path)
        self.assertEqual(len(detail[0]["payload_path_shelf"]), len(detail[0]["arm_path_rad"]))

    def test_extended_roll_keeps_first_pose_and_samples_new_slide(self):
        path = np.repeat(np.eye(4)[None], 3, axis=0)
        path[1:, 0, 3] = -.006
        path[-1, :3, :3] = Rotation.from_euler("y", -1., degrees=True).as_matrix()
        extended = extend_lateral_prefix(path, -.003)
        np.testing.assert_allclose(extended[0], path[0])
        np.testing.assert_allclose(extended[1:-1, 0, 3], np.linspace(-.006, -.009, 7))
        np.testing.assert_allclose(extended[-1, :3, :3], path[-1, :3, :3])
        with self.assertRaisesRegex(ValueError, "original slot"):
            extend_lateral_prefix(path, .003)

    def test_reverse_jaw_loader_only_accepts_checked_dry_approaches(self):
        admitted = dict(jaw_side=-1., matched_pads=True, bilateral_checks=[{}, {}, {}],
                        approach=dict(status="open_approach_checked"))
        incomplete = dict(admitted, approach=dict(status="open_approach_rejected"))
        grasp = dict(arm_commands=0, closure_commands=0, approach_hint=dict(axial_offset_m=0., jaw_side=-1.),
                     candidates=[incomplete, admitted])
        observation = dict(catalog_pose=dict(origin_m=[.5, -.2, .6], upright=[0., 0., 1.]))
        active = dict(grasp_screen=grasp, observation=observation)
        t = dict(case="CherrySodaCan", impulse="cherry_pivot_threshold", active_view=active)
        data = json.dumps(dict(trials=[t])).encode()
        archive = SimpleNamespace(read_bytes=lambda: data)
        _, candidates = load_candidates(archive, hashlib.sha256(data).hexdigest())
        self.assertEqual([i for i, _ in candidates], [1])
        with self.assertRaisesRegex(ValueError, "digest"):
            load_candidates(archive, "0" * 64)

    def test_front_setback_starts_from_actual_pose_and_is_sampled(self):
        path = np.repeat(np.eye(4)[None], 2, axis=0)
        path[1, 0, 3] = -.001
        staged = front_setback(path, .006)
        self.assertEqual(staged.shape, (14, 4, 4))
        np.testing.assert_allclose(staged[:13, 1, 3], np.linspace(0., -.006, 13))
        np.testing.assert_allclose(staged[-1, :3, 3], [-.001, -.006, 0.])
        np.testing.assert_allclose(path[:, 1, 3], 0.)

    def test_lateral_first_finishes_the_side_step_before_changing_depth(self):
        path = np.repeat(np.eye(4)[None], 4, axis=0)
        path[1:3, 0, 3] = [-.0005, -.001]
        path[3, 0, 3] = -.001
        path[3, :3, :3] = Rotation.from_euler("y", -1., degrees=True).as_matrix()
        staged = front_setback(path, .001, lateral_first=True)
        np.testing.assert_allclose(staged[:3], path[:3])
        np.testing.assert_allclose(staged[3:5, 1, 3], [-.0005, -.001])
        np.testing.assert_allclose(staged[-1, :3, :3], path[-1, :3, :3])

    def test_initial_grip_offset_is_rotated_not_changed_in_magnitude(self):
        initial = np.eye(4)
        roll = np.eye(4)
        roll[:3, :3] = Rotation.from_euler("y", -90, degrees=True).as_matrix()
        roll[:3, 3] = [.51, -.2, .61]
        for delta in (-.001, .001):
            variant = lateral_pose_variant(roll, initial, delta, transport=True)
            np.testing.assert_allclose(variant[:3, 3] - roll[:3, 3], [0., 0., delta], atol=1e-12)
            variant = lateral_pose_variant(roll, initial, delta, transport=False)
            np.testing.assert_allclose(variant[:3, 3] - roll[:3, 3], [delta, 0., 0.], atol=1e-12)

    def test_roll_must_keep_calibrated_support_and_stay_inside_edges(self):
        skin = np.array([[0., 0., 0.], [.002, .002, 0.], [0., 0., .10]])
        limits = (0., np.array([-.1, -.1]), np.array([.1, .1]))
        pose = np.eye(4)
        check_support_envelope(pose, skin, limits)
        for position in ([0., 0., .0031], [0., 0., -.0031], [.097, 0., 0.]):
            pose[:3, 3] = position
            with self.assertRaisesRegex(Rejected, "support"):
                check_support_envelope(pose, skin, limits)

    def test_common_jaws_do_not_skip_unsafe_intermediate_closure(self):
        checker = SimpleNamespace(jaws=[7, 8], pp=SimpleNamespace(move_group_link_id=0,
            pinocchio_model=SimpleNamespace(compute_forward_kinematics=lambda _: None,
                get_link_pose=lambda _: SimpleNamespace(to_transformation_matrix=lambda: np.eye(4)))))
        closed = np.r_[np.zeros(7), .030, .030]

        def protected(_checker, _package, q, *_a):
            if .0308 < q[7] < .031:
                raise Rejected("unintended jaw contact")
            return set(), 0.

        dummy = SimpleNamespace(CollisionRequest=lambda **_kw: object())
        with patch.dict("sys.modules", {"mplib.collision_detection.fcl": dummy}), patch(
                "screen_supported_roll_arm96.pad_and_arm_contacts", side_effect=protected):
            result, audit = common_closed_jaws(checker, np.eye(4), closed, np.array([.0312, .0312]))
        self.assertIsNone(result)
        self.assertEqual(audit["reason"], "unintended jaw contact")


if __name__ == "__main__":
    unittest.main()
