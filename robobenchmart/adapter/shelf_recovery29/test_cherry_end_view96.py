import unittest
from types import SimpleNamespace
from unittest.mock import mock_open, patch

import numpy as np

from cherry_end_view96 import axial_support, choose_supported_band
from cherry_visible_band96 import alternate_steered_bands, visible_bands
from paired_cherry_end_fit import measure_end, paired_plane_axis, paired_wrist_body_points, verify_fixed_return
from recovery import Rejected


class EndViewSupportTest(unittest.TestCase):
    def test_opposite_support_band_needs_independent_depth_on_the_other_side(self):
        samples = [(.016, 102), (.007, 117), (-.016, 11), (-.013, 13), (-.007, 17)]
        self.assertEqual(choose_supported_band(samples), .016)
        self.assertEqual(choose_supported_band(samples, opposite=True), -.007)
        self.assertIsNone(choose_supported_band(samples[:3], opposite=True))
        self.assertIsNone(choose_supported_band([(-.016, 11)]))

    def test_new_wrist_support_rejects_cap_and_distant_surface(self):
        pose = dict(origin_m=[0., 0., 0.], upright=[0., 0., 1.])
        model = SimpleNamespace(z=np.array([0., .12]), radius=np.array([.03, .03]))
        samples = np.array([[.03, 0., .04], [.03, 0., .002], [.04, 0., .045]])
        fake = mock_open()
        with (patch("paired_cherry_end_fit.np.load", fake),
              patch("paired_cherry_end_fit.depth_points", return_value=(samples, np.zeros((3, 3)), None)),
              patch("paired_cherry_end_fit.rgb_bins", side_effect=(np.zeros(3, int), np.zeros(3, int)))):
            cloud, counts = paired_wrist_body_points(pose, model, {1: "scan.npz"}, np.eye(4),
                                                     np.empty((0, 3)), np.zeros((3, 3)))
        np.testing.assert_array_equal(cloud, samples[:1])
        self.assertEqual(counts, {1: 1})

    def test_paired_plane_fit_corrects_only_agreeing_normals(self):
        origin, axis = np.zeros(3), np.array([0., 0., 1.])
        patches = []
        for side, z in ((-1, .001), (1, .116)):
            points = np.array([[x, y, z + .025 * x] for x in np.linspace(-.009, .009, 5)
                               for y in np.linspace(-.009, .009, 5)])
            patches.append(measure_end(points, np.array([0., 0., side * .4]), origin, axis,
                                       .115, .0325, side, plane=True))
        actual, angles = paired_plane_axis(axis, patches)
        self.assertLess(actual[0], -.024)
        self.assertLess(angles["end_normal_disagreement_deg"], .001)
        patches[1]["plane"]["slopes"] = [0., 0.]
        with self.assertRaises(Rejected):
            paired_plane_axis(axis, patches)

    def test_return_requires_same_depth_points_in_two_fixed_views(self):
        rgb = np.zeros((8, 8, 3))
        depth = np.ones((8, 8))
        k = np.diag([300., 300., 1.])
        frame = np.eye(4)
        views = {name: (depth, rgb, k, frame) for name in ("head", "right_head")}
        selected = [(name, y, x) for name in views for y in range(5) for x in range(5)]
        self.assertEqual(verify_fixed_return(views, views, selected)["status"], "fixed_return_depth_confirmed")
        shifted = dict(views, head=(depth + .001, rgb, k, frame))
        self.assertEqual(verify_fixed_return(views, shifted, selected)["status"], "fixed_return_depth_not_confirmed")

    def test_end_offset_uses_planar_interior_and_faces_correct_side(self):
        points = np.array([[x, y, .116] for x in np.linspace(-.009, .009, 5)
                           for y in np.linspace(-.009, .009, 5)])
        origin, axis = np.zeros(3), np.array([0., 0., 1.])
        receipt = measure_end(points, np.array([0., 0., .4]), origin, axis, .115, .0325, 1)
        self.assertAlmostEqual(receipt["axial_shift_m"], .001)
        with self.assertRaisesRegex(Rejected, "designated can end"):
            measure_end(points, np.array([0., 0., -.4]), origin, axis, .115, .0325, 1)
        with self.assertRaisesRegex(Rejected, "12 measured"):
            measure_end(points[:8], np.array([0., 0., .4]), origin, axis, .115, .0325, 1)

    def test_alternate_grasps_keep_depth_coverage_and_correct_sides(self):
        bands = [dict(offset_m=.013, point_count=12), dict(offset_m=-.019, point_count=11),
                 dict(offset_m=.016, point_count=30)]
        self.assertEqual(alternate_steered_bands(bands), [(.013, -1.)])
        bands[1]["point_count"] = 12
        self.assertEqual(alternate_steered_bands(bands), [(.013, -1.), (-.019, 1.)])

    def test_counts_the_visible_points_along_the_measured_axis(self):
        axis = np.array([.6, .8, 0.])
        center = np.array([.5, -.2, .6])
        degrees = np.array([-.020, -.010, .010, .019, .040, .042])
        points = center + degrees[:, None] * axis
        self.assertEqual(axial_support(points, center, axis), 3)

    def test_visible_band_changes_position_not_minimum_support(self):
        axis = np.array([.6, .8, 0.])
        center = np.array([.5, -.2, .6])
        points = center + np.r_[np.full(7, .020), np.full(6, -.005)][:, None] * axis
        measured, picks = visible_bands(points, center, axis)
        self.assertEqual(measured[0]["point_count"], 7)
        self.assertEqual(picks, [(.016, -1.)])


if __name__ == "__main__":
    unittest.main()
