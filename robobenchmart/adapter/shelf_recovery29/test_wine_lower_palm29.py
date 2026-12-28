from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from wine_lower_palm29 import compound_rolling_pose, guided_pose, min_patch_lowering, rolling_pose
from wine_palm_wrench29 import summarize_load


class LowerPalmTest(unittest.TestCase):
    def test_side_palm_impulse_has_moment_about_shelf_depth_axis(self):
        groups = dict(palm=[([0., 0., .30], [.004, 0., 0.])], deck=[([0., 0., 0.], [0., 0., .02])], other=[])
        result = summarize_load(groups, .01)
        self.assertEqual(result["status"], "audited")
        np.testing.assert_allclose(result["wrenches"]["palm"]["moment_about_deck_centroid_nm"], [0., .12, 0.])
        groups["deck"] = [([0., 0., 0.], [0., 0., -.02])]
        self.assertEqual(summarize_load(groups, .01)["status"], "deck_impulse_sign_unverified")

    def test_rolling_rotates_the_palm_without_translating_the_contact_material_point(self):
        palm = np.eye(4)
        palm[:3, 3] = [.02, .06, .23]
        point = np.array([.018, 0., .284])
        local = point - palm[:3, 3]
        for angle in (-8., 8.):
            result = rolling_pose(palm, point, np.array([0., 0., 1.]), np.array([1., 0., 0.]), angle)
            np.testing.assert_allclose(result[:3, :3] @ local + result[:3, 3], point, atol=1.e-12)
            np.testing.assert_allclose(Rotation.from_matrix(result[:3, :3]).as_rotvec(),
                                       [0., np.deg2rad(angle), 0.], atol=1.e-12)

    def test_rotating_the_palm_keeps_the_selected_point_on_the_new_bottle_band(self):
        palm = np.eye(4)
        axis = np.array([0., 0., 1.])
        outward = np.array([1., 0., 0.])
        p = np.array([.018, 0., .284])
        model = SimpleNamespace(z=[0., .27, .28, .31], radius=[.034, .034, .018, .018])
        goal = guided_pose(palm, p, axis, outward, model, .284, .008, True)
        np.testing.assert_allclose(goal[:3, :3] @ p + goal[:3, 3], [.0244, 0., .276], atol=1.e-12)
        self.assertLessEqual(Rotation.from_matrix(goal[:3, :3]).magnitude(), np.deg2rad(8.) + 1.e-12)

    def test_compound_roll_keeps_one_contact_anchored_and_changes_both_axes(self):
        palm = np.eye(4)
        palm[:3, 3] = [.02, .06, .23]
        point = np.array([.018, 0., .284])
        local = point - palm[:3, 3]
        for twist in (-6., 6.):
            result = compound_rolling_pose(palm, point, np.array([0., 0., 1.]), np.array([1., 0., 0.]),
                                           (9., twist))
            np.testing.assert_allclose(result[:3, :3] @ local + result[:3, 3], point, atol=1.e-12)
            np.testing.assert_allclose(Rotation.from_matrix(result[:3, :3]).as_rotvec(),
                                       np.deg2rad([twist, 9., 0.]), atol=1.e-12)

    def test_overlap_of_patches_is_not_a_verified_lower_contact(self):
        self.assertAlmostEqual(min_patch_lowering([.29, .296], [.281, .285]), .005)
        self.assertLess(min_patch_lowering([.29, .296], [.277, .292]), 0.)
