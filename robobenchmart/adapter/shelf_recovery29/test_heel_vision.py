import unittest

import numpy as np

from closure_tracking import project_surface, read_surface
from cola_heel_vision import stationary_ray_evidence


class HeelVisionTest(unittest.TestCase):
    def test_pixel_half_offset_and_camera_translation(self):
        k = np.array([[200., 0., 50.], [0., 200., 40.], [0., 0., 1.]])
        pose = np.eye(4)
        obs = dict(wrist_intrinsic_cv=k, wrist_world_from_camera_cv=pose, wrist_depth_m=np.full((80, 100), .40),
                   wrist_rgb=np.zeros((80, 100, 3), dtype=np.uint8))
        pts, _, seen = read_surface(obs, "wrist", np.eye(4), np.array([[50, 40], [30, 20]]))
        self.assertTrue(seen.all())
        pose[0, 3] += .018
        projected, visible = project_surface(obs, "wrist", np.eye(4), pts)
        self.assertTrue(visible.all())
        np.testing.assert_allclose(projected, [[41., 40.], [21., 20.]])
        pts[:, 2] *= -1.
        _, visible = project_surface(obs, "wrist", np.eye(4), pts)
        self.assertFalse(visible.any())

    def test_requires_depth_agreement_and_distributed_target_rays(self):
        source = np.c_[np.linspace(0., .25, 60), np.zeros((60, 2))]
        axis = np.array([1., 0., 0.])
        color_agrees = np.ones(60, dtype=bool)
        color_agrees[:10] = False
        self.assertTrue(stationary_ray_evidence(source, source, axis, color_agrees, .27)["passed"])
        self.assertFalse(stationary_ray_evidence(source, source + [0., 0., .001], axis, color_agrees, .27)["passed"])
        self.assertFalse(stationary_ray_evidence(source * .2, source * .2, axis, color_agrees, .27)["passed"])

    def test_only_measured_foreground_can_explain_missing_rays(self):
        p = np.c_[np.linspace(0., .25, 70), np.zeros((70, 2))]
        axis = np.array([1., 0., 0.])
        occluded = np.arange(70) % 2 == 0
        self.assertFalse(stationary_ray_evidence(p, p, axis, ~occluded, .27)["passed"])
        self.assertTrue(stationary_ray_evidence(p, p, axis, ~occluded, .27, foreground=occluded)["passed"])
        unknown = occluded | (np.arange(70) % 3 == 0)
        self.assertFalse(stationary_ray_evidence(p, p, axis, ~unknown, .27, foreground=occluded)["passed"])
