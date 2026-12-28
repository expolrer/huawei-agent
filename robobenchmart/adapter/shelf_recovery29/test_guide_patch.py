import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from guide_patch import fit_support_patch, lowest_support_level


class GuidePatchTests(unittest.TestCase):
    def test_patch_ignores_larger_lower_region_outside_guide_footprint(self):
        basis = Rotation.from_euler("y", -9., degrees=True).as_matrix()
        local = np.array([[0., 0., 0.], [.001, 0., .0003], [0., .001, .0005], [.05, .02, -.03]])
        points = local @ basis.T
        pose = np.eye(4)
        patch = fit_support_patch(points, pose, np.zeros(3), basis, [.01, .01])
        np.testing.assert_allclose(patch, points[:3])
        original = lowest_support_level(patch, pose, basis[:, 2], np.zeros(3))
        pose[:3, 3] = .0005 * basis[:, 2]
        self.assertAlmostEqual(lowest_support_level(patch, pose, basis[:, 2], np.zeros(3)) - original, .0005)

    def test_no_plan_without_a_supported_patch(self):
        with self.assertRaisesRegex(ValueError, "too few payload samples"):
            fit_support_patch(np.tile([.1, .1, 0.], (8, 1)), np.eye(4), np.zeros(3), np.eye(3), [.01, .01])


if __name__ == "__main__":
    unittest.main()
