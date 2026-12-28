import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from cherry_head_acquisition import observed_package_hypotheses, rank_head_goal, sample_head_views
from recovery import Rejected


class HeadAcquisitionTest(unittest.TestCase):
    def test_visibility_rank_requires_coverage_for_all_remaining_pose_options(self):
        def view(gaps, counts):
            return dict(visible_pixels=30, visible_span_m=.035,
                        pose_separation=[dict(absolute_p90_m=g, common_pixels=c) for g, c in zip(gaps, counts)])

        readable = view([.0008, .0004, .0007], [20, 20, 20])
        incomplete = view([.002, .002, .002], [20, 11, 20])
        self.assertIsNone(rank_head_goal(dict(views={"head": incomplete})))
        self.assertEqual(rank_head_goal(dict(views={"head": readable, "right_head": incomplete})), (.0004, 30))

    def test_contrast_uses_optical_depth_at_the_same_visible_pixels(self):
        import trimesh
        from grasp_visibility import predicted_pixels

        box = trimesh.creation.box(extents=[.12, .12, .12])
        box.apply_translation([0., 0., 1.])
        camera = np.diag([350., 350., 1.])
        camera[:2, 2] = 40.
        change = np.eye(4)
        change[2, 3] = .0005
        report = predicted_pixels(box, trimesh.Trimesh(), np.eye(4), camera, (80, 80),
                                  np.array([0., 1., 0.]), np.array([0., 0., 1.]), contrasts=(change,))
        self.assertGreater(report["pose_separation"][0]["common_pixels"], 100)
        self.assertAlmostEqual(report["pose_separation"][0]["absolute_p90_m"], .0005, places=8)

    def setUp(self):
        self.q = np.zeros((1, 15))
        hold = SimpleNamespace(robot=SimpleNamespace(get_qpos=lambda: self.q), env=object(),
                               joints={"head_pan_joint": (13,), "head_tilt_joint": (14,)},
                               joints_now=lambda: self.q[0, :13].copy())
        self.guard = SimpleNamespace(hold=hold, target=object(), step=Mock(side_effect=self.step),
                                     held=Mock(return_value=True), finger_readback=Mock(return_value={
                                         "left": dict(passes_grasp_check=True, force_n=.7),
                                         "right": dict(passes_grasp_check=True, force_n=.6)}))

    def step(self, arm, grip, *, head):
        np.testing.assert_array_equal(arm, np.zeros(7))
        self.assertEqual(grip, -.6)
        self.q[0, 13:] = head

    def test_head_path_checks_each_pose_and_returns_without_arm_command_change(self):
        def plan(_env, _target, _frame, _planner, poses, tilt, pan):
            self.assertEqual(len(poses), 9)
            return dict(status="head_scan_path_verified", head_path=[[0., 0.], [pan, tilt]])

        result = {}
        with (patch("cherry_head_acquisition.checked_head_scan", side_effect=plan),
              patch("cherry_head_acquisition.matrix", return_value=np.eye(4)),
              patch("cherry_head_acquisition.capture") as capture):
            self.guard.env = SimpleNamespace(get_obs=lambda: {})
            self.guard.hold.env = self.guard.env
            sample_head_views(self.guard, np.eye(4), None, np.eye(4), np.zeros(7), -.6,
                              Path("."), "held", result)
        np.testing.assert_array_equal(self.q, np.zeros_like(self.q))
        self.assertEqual(capture.call_count, 2)
        self.assertEqual(len(result["accepted"]), 2)
        self.assertFalse(result["motion_authorized"])

    def test_grasp_loss_aborts_before_capturing_an_admitted_view(self):
        self.guard.held.side_effect = [True, False]
        result = {}
        with (patch("cherry_head_acquisition.matrix", return_value=np.eye(4)),
              patch("cherry_head_acquisition.checked_head_scan",
                    return_value=dict(status="head_scan_path_verified", head_path=[[0., 0.], [.27, .22]])),
              patch("cherry_head_acquisition.capture") as capture):
            with self.assertRaisesRegex(Rejected, "preserve verified finger contact"):
                sample_head_views(self.guard, np.eye(4), None, np.eye(4), np.zeros(7), -.6,
                                  Path("."), "held", result)
        capture.assert_not_called()
        self.assertEqual(len(observed_package_hypotheses(np.eye(4))), 9)


if __name__ == "__main__":
    unittest.main()
