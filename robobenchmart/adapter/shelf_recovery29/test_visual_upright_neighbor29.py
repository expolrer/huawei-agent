import unittest

import numpy as np

from recovery import Rejected
from visual_upright_neighbor29 import calibrated_origin, stock_points


class VisualNeighborTests(unittest.TestCase):
    def test_removes_spawn_lift_only_from_vertical_support(self):
        record = {"collision_min_m": [.69, -.25, .582], "collision_max_m": [.75, -.19, .7]}
        np.testing.assert_allclose(calibrated_origin(record, .002), [.72, -.22, .58], atol=1e-12)
        with self.assertRaises(Rejected):
            calibrated_origin(record, .015)

    def test_crop_excludes_shelf_and_points_outside_the_can_shell(self):
        points = np.array([[.032, 0., .04], [.032, 0., .002], [.008, 0., .04], [.042, 0., .04]])
        np.testing.assert_array_equal(stock_points(points, .033, .118), points[:1])
