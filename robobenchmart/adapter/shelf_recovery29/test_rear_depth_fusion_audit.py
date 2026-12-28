import unittest

import numpy as np

from radial_pose import RadialProfile, axes
from recovery import Rejected
from rear_depth_fusion_audit import centered_depth, deck_origin, fit_on_deck


class RearDeckFitTests(unittest.TestCase):
    def setUp(self):
        self.profile = RadialProfile(np.array([0., .008, .048, .092, .120, .150]),
                                     np.array([.025, .028, .028, .028, .017, .017]))
        self.axis = np.array([.038, -.021, 1.])
        self.axis /= np.linalg.norm(self.axis)

    def test_tilted_catalog_surface_touches_deck(self):
        origin = deck_origin(self.profile, [1.08, -.17], self.axis, 1.38)
        u, v = axes(self.axis)
        xyz = self.profile.support_points(1024) @ np.column_stack((u, v, self.axis)).T + origin
        self.assertAlmostEqual(float(xyz[:, 2].min()), 1.38, places=7)
        np.testing.assert_allclose(origin[:2], [1.08, -.17])

    def test_support_prior_recovers_tilt_without_pose_input(self):
        origin = deck_origin(self.profile, [1.08, -.17], self.axis, 1.38)
        u, v = axes(self.axis)
        angle, h = np.meshgrid(np.linspace(-1.4, 1.4, 17), np.linspace(.012, .146, 27))
        radius = np.interp(h, self.profile.z, self.profile.radius)
        points = (origin + h[..., None] * self.axis + (radius * np.cos(angle))[..., None] * u
                  + (radius * np.sin(angle))[..., None] * v).reshape(-1, 3)
        result = fit_on_deck(points, self.profile, {"origin_m": [1.081, -.172, 1.384],
                                                   "upright": [.015, .01, .999]}, 1.38)
        np.testing.assert_allclose(result["origin_m"], origin, atol=3e-5)
        np.testing.assert_allclose(result["upright"], self.axis, atol=3e-4)

    def test_narrow_vertical_span_is_not_admitted(self):
        points = np.c_[1.08 + np.linspace(-.01, .01, 80),
                       np.full(80, -.15), np.full(80, 1.42)]
        with self.assertRaises(Rejected):
            fit_on_deck(points, self.profile, {"origin_m": [1.08, -.17, 1.38],
                                              "upright": [0., 0., 1.]}, 1.38)

    def test_mm_midpoint_preserves_invalid_and_rejects_other_depth_encodings(self):
        depth = np.array([[0., .9, 1.001, np.nan]], dtype=np.float32)
        view = {"head": (depth, None, np.eye(3), np.eye(4))}
        centered = centered_depth(view, .001)["head"][0]
        np.testing.assert_allclose(centered, [[0., .9005, 1.0015, np.nan]], atol=1e-7)
        self.assertEqual(depth[0, 1], np.float32(.9))
        with self.assertRaises(Rejected):
            centered_depth({"head": (np.array([[.9005]]), None, np.eye(3), np.eye(4))}, .001)


if __name__ == "__main__":
    unittest.main()
