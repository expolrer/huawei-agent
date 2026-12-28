import unittest

import numpy as np

from yogurt_lane_visual_gap import paired_sweep, shelf_pose


class PairedBottleClearanceTests(unittest.TestCase):
    def test_geometry_is_seated_by_collision_hull_not_visual_base(self):
        lowest = np.array([[-.015, -.02, -.0005], [.018, .017, 0.], [0., 0., .14]])
        pose = shelf_pose({"origin_m": [1., -.18, 1.5], "upright": [-.02, -.04, .999]}, lowest, 1.38, 120)
        self.assertAlmostEqual(float(np.min(lowest @ pose[2, :3] + pose[2, 3])), 1.38)
        np.testing.assert_allclose(pose[:2, 3], [1., -.18])

    def test_independent_offsets_keep_adverse_combinations(self):
        front, rear = np.eye(4), np.eye(4)
        rear[1, 3] = .0008

        def compare(f, r):
            gap = float(r[1, 3] - f[1, 3])
            return (dict(status="separated", gap_m=gap) if gap > 0 else
                    dict(status="overlap", contacts=[dict(depth_m=-gap)]))

        result = paired_sweep(front, rear, compare, (-.92329, .38410))
        start = result["at_rest"]
        self.assertEqual(start["front_only"]["checked"], 9)
        self.assertEqual(start["front_only"]["unsafe"], 3)
        self.assertEqual(start["independent"]["checked"], 81)
        self.assertEqual(start["independent"]["unsafe"], 27)
        self.assertAlmostEqual(start["independent"]["worst"]["contacts"][0]["depth_m"], .0012)
        self.assertAlmostEqual(start["nominal"]["tightest_separated_gap_m"], .0008)
        self.assertEqual(start["independent"], result["lateral_025"]["independent"])
        self.assertAlmostEqual(result["toward_aisle_025"]["nominal"]["tightest_separated_gap_m"], .00105)


if __name__ == "__main__":
    unittest.main()
