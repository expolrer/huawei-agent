import unittest

import numpy as np

from depth_target_component import connected_surface, extend_lateral_bounds


class ConnectedSurfaceTest(unittest.TestCase):
    def test_connected_pixels_do_not_cross_a_depth_edge(self):
        y, x = np.indices((2, 4)).reshape(2, -1)
        points = np.column_stack((x * .004, y * .004, np.where(x < 2, .5, .53)))
        np.testing.assert_array_equal(connected_surface(points, (y, x), {(0, 0)}), [0, 1, 4, 5])

    def test_missing_seed_does_not_admit_unconnected_pixels(self):
        y, x = np.indices((2, 2)).reshape(2, -1)
        points = np.column_stack((x * .004, y * .004, np.full(4, .5)))
        self.assertEqual(connected_surface(points, (y, x), {(2, 3)}).size, 0)

    def test_expands_only_a_witnessed_lateral_edge(self):
        box = [[-.1, -.2, .5], [.1, .2, .8]]
        seed = np.zeros((20, 3))
        seed[:8, 0] = .095
        result = extend_lateral_bounds(box, seed, .28)
        np.testing.assert_allclose(result, [[-.1, -.2, .5], [.33, .2, .8]])
        np.testing.assert_allclose(extend_lateral_bounds(box, seed[1:], .28), box)


if __name__ == "__main__":
    unittest.main()
