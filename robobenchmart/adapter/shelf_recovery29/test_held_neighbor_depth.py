import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from held_neighbor_depth import fit_package, stock_occupied_union, supported_center_height
from radial_pose import RadialProfile


class SupportedNeighborFitTest(unittest.TestCase):
    def setUp(self):
        self.model = RadialProfile(np.linspace(0., .115, 9), np.full(9, .0325))

    def test_center_height_keeps_lowest_rim_on_the_deck(self):
        angle = np.deg2rad(5.)
        axis = np.array([np.sin(angle), 0., np.cos(angle)])
        self.assertAlmostEqual(supported_center_height(self.model, axis, .58),
                               .58 + .0575 * np.cos(angle) + .0325 * np.sin(angle))

    def test_observed_side_estimates_xy_and_tilt_with_height_bound_to_support(self):
        deck = .58
        rotation = Rotation.from_euler("x", 3., degrees=True)
        axis = rotation.apply([0., 0., 1.])
        center = np.array([.53, -.155, supported_center_height(self.model, axis, deck)])
        side = self.model.support_points(32)
        side = side[(side[:, 0] >= -.01) & (side[:, 2] > .01) & (side[:, 2] < .105)]
        side[:, 2] -= .5 * self.model.z[-1]
        fit = fit_package(rotation.apply(side) + center, self.model, center + [.004, -.003, .008],
                          [0., 0., 1.], support_deck_z=deck)
        np.testing.assert_allclose(fit["center_slot_m"], center, atol=.0002)
        self.assertTrue(fit["tilt_within_prior"])
        self.assertLess(fit["holdout_p90_m"], .0002)
        with self.assertRaises(ValueError):
            fit_package(side, self.model, center, [1., 0., 0.], support_deck_z=deck)

    def test_visible_stock_can_only_add_occupied_space(self):
        nominal = [[-.0325, -.0325, 0.], [.0325, .0325, .115]]
        seed = dict(optimizer_converged=True, near_fit_limit=False, tilt_within_prior=True,
                    points=30, holdout_p90_m=.0005, side_direction_span_deg=95., axial_span_m=.07,
                    center_slot_m=[.004, 0., .0575], up_slot=[0., 0., 1.])
        left = dict(seed, center_slot_m=[.003, 0., .0575])
        weak = stock_occupied_union(dict(head=seed, fused=seed), self.model, nominal)
        self.assertEqual(weak["occupied_bounds_m"], nominal)
        self.assertEqual(weak["status"], "stock_vision_unresolved")
        clash = stock_occupied_union(dict(head=seed, wrist=dict(seed, center_slot_m=[.02, 0., .0575])),
                                     self.model, nominal)
        self.assertEqual(clash["status"], "stock_vision_unresolved")
        checked = stock_occupied_union(dict(head=seed, wrist=left), self.model, nominal)
        self.assertEqual(checked["status"], "stock_vision_occupied_union")
        self.assertAlmostEqual(checked["occupied_bounds_m"][1][0], .0405)
        self.assertTrue(np.all(np.asarray(checked["occupied_bounds_m"])[0] <= nominal[0]))
        self.assertFalse(checked["clearance_verified"])


if __name__ == "__main__":
    unittest.main()
