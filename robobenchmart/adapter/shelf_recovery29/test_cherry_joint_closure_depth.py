import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cherry_joint_closure_depth import agreement_volume, differential_surface_score, inspect_joint_closure


class JointClosureDepthTest(unittest.TestCase):
    def test_differential_uses_both_measured_eyes_and_does_not_ignore_missing_rays(self):
        eyes = [np.array([0., 0., 0.]), np.array([.0002, 0., 0.])]
        rays = [(eye, np.tile([0., 0., 1.], (12, 1)), np.full(12, .8 + index * .001))
                for index, eye in enumerate(eyes)]
        with patch("cherry_joint_closure_depth.camera_ray_lengths", side_effect=(np.full(12, .79), np.full(12, .791))) as cast:
            result = differential_surface_score(None, rays, np.eye(4), np.eye(4))
        np.testing.assert_array_equal(cast.call_args_list[1].args[1], eyes[1])
        self.assertTrue(result["compatible"])
        damaged = np.r_[np.full(10, .791), [np.nan, np.nan]]
        with patch("cherry_joint_closure_depth.camera_ray_lengths", side_effect=(np.full(12, .79), damaged)):
            weak = differential_surface_score(None, rays, np.eye(4), np.eye(4))
        self.assertFalse(weak["compatible"])
        self.assertEqual(weak["status"], "insufficient_projected_body")
        with patch("cherry_joint_closure_depth.camera_ray_lengths", side_effect=(np.full(12, .79), np.full(12, .793))):
            conflict = differential_surface_score(None, rays, np.eye(4), np.eye(4))
        self.assertEqual(conflict["status"], "differential_contradiction")

    def test_pose_family_retains_compatibility_outside_the_motion_window(self):
        rows = [dict(compatible=True, center_m=[.0003, 0., 0.], shift_m=.0003,
                     axis_change_deg=.1, search_boundary=False),
                dict(compatible=True, center_m=[.0007, 0., 0.], shift_m=.0007,
                     axis_change_deg=.1, search_boundary=True),
                dict(compatible=False, center_m=[.005, 0., 0.], shift_m=.005,
                     axis_change_deg=1.5, search_boundary=True)]
        result = agreement_volume(rows)
        self.assertEqual(result["compatible_count"], 2)
        self.assertEqual(result["shift_bounds_m"], [.0003, .0007])
        self.assertFalse(result["all_inside_original_window"])
        self.assertTrue(result["touches_search_boundary"])
        self.assertFalse(result["motion_authorized"])

    def test_absolute_wrist_depth_cannot_replace_independent_head_observation(self):
        args = (np.eye(4), np.eye(4), SimpleNamespace(z=[0., .115], radius=np.array([.0325])),
                np.ones(13), None, None, .58, -.26)
        before = {view + "_world_from_camera_cv": np.eye(4) for view in ("head", "right_head")}
        moved = dict(before, head_world_from_camera_cv=np.eye(4))
        moved["head_world_from_camera_cv"][0, 3] = .0001
        self.assertIn("moved", inspect_joint_closure(before, moved, *args)["reason"])
        empty = (np.zeros((0, 3)), np.zeros((0, 3)), dict(matched=0))
        with patch("cherry_joint_closure_depth.match_pair", return_value=empty):
            result = inspect_joint_closure(before, before, *args)
        self.assertIn("too few labeled points", result["reason"])
        self.assertFalse(result["motion_authorized"])


if __name__ == "__main__":
    unittest.main()
