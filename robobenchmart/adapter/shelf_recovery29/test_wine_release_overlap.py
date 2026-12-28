import unittest
from itertools import product

import numpy as np

from wine_release_bias29 import convex_overlap_mm3, embedded_triangle_area_mm2


class ConvexOverlapTests(unittest.TestCase):
    def test_box_overlap_is_measured_in_cubic_millimetres(self):
        box = np.array(list(product((0., .002), repeat=3)))
        self.assertAlmostEqual(convex_overlap_mm3(box, box), 8.)
        self.assertAlmostEqual(convex_overlap_mm3(box, box + [.001, 0., 0.]), 4.)
        self.assertAlmostEqual(convex_overlap_mm3(box, box + [.002, 0., 0.]), 0.)
        self.assertAlmostEqual(convex_overlap_mm3(box, box + [.0021, 0., 0.]), 0.)

    def test_triangle_part_is_clipped_to_the_box_in_square_millimetres(self):
        box = np.array(list(product((0., .002), repeat=3)))
        triangle = np.array([[-.001, 0., .0005], [.001, 0., .0005], [.001, .002, .0005]])
        self.assertAlmostEqual(embedded_triangle_area_mm2(triangle, [[0, 1, 2]], box), 1.5)
        self.assertAlmostEqual(embedded_triangle_area_mm2(triangle + [0., 0., .002], [[0, 1, 2]], box), 0.)
