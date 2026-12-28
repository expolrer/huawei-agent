import unittest

import numpy as np

from recovery import Rejected
from supported_can_roll96 import supported_poses


class SupportedCanRollTest(unittest.TestCase):
    def setUp(self):
        theta = np.linspace(0., 2. * np.pi, 144, endpoint=False)
        rim = np.c_[.035 * np.cos(theta), .035 * np.sin(theta), np.zeros(144)]
        self.skin = np.r_[rim, rim + [0., 0., .12]]
        self.pose = np.eye(4)
        self.pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        self.pose[2, 3] = .035

    def test_deck_support_for_both_rotation_directions(self):
        for rolling in (False, True):
            for sign in (1, -1):
                poses = list(supported_poses(self.pose, self.skin, 0., sign, rolling_contact=rolling))
                self.assertEqual(len(poses), 91)
                for pose, support in poses:
                    skin = self.skin @ pose[:3, :3].T + pose[:3, 3]
                    self.assertAlmostEqual(skin[:, 2].min(), 0.)
                    self.assertGreater(len(support), 0)
                self.assertAlmostEqual(poses[-1][0][2, 2], sign)

    def test_slide_is_sampled_before_rotation(self):
        seq = list(supported_poses(self.pose, self.skin, 0., 1, rolling_contact=True, shift_x_m=-.003))
        slide = np.stack([m for m, _ in seq[:7]])
        np.testing.assert_allclose(slide[:, 0, 3], np.linspace(0., -.003, 7))
        np.testing.assert_allclose(slide[:, :3, :3], np.repeat(self.pose[None, :3, :3], 7, axis=0))
        with self.assertRaises(Rejected):
            list(supported_poses(self.pose, self.skin, 0., 1, shift_x_m=-.007))

    def test_does_not_snap_unanchored_current_pose_down_to_shelf(self):
        self.pose[2, 3] += .004
        with self.assertRaisesRegex(Rejected, "calibrated deck support"):
            list(supported_poses(self.pose, self.skin, 0., 1, rolling_contact=True))

    def test_near_upright_roll_starts_at_each_observed_support(self):
        from scipy.spatial.transform import Rotation

        self.pose[:3, :3] = Rotation.from_euler("y", 18., degrees=True).as_matrix()
        self.pose[2, 3] = -(self.skin @ self.pose[2, :3]).min()
        with self.assertRaises(Rejected):
            list(supported_poses(self.pose, self.skin, 0., 1, rolling_contact=True))
        poses = list(supported_poses(self.pose, self.skin, 0., 1, rolling_contact=True, near_upright=True))
        np.testing.assert_allclose(poses[0][0], self.pose, atol=1e-12)
        self.assertAlmostEqual(poses[-1][0][2, 2], 1.)


if __name__ == "__main__":
    unittest.main()
