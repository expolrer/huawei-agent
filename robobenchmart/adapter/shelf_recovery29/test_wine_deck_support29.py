import unittest

import numpy as np

from wine_deck_support29 import polygon_margin, scan, support_region


class WineSupportTest(unittest.TestCase):
    def test_deck_clips_overhanging_polygon(self):
        p = np.array([[-.03, -.04, 0.], [.03, -.04, 0.], [-.03, .03, 0.], [.03, .03, 0.]])
        edges = np.array([[0, 1], [0, 2], [1, 3], [2, 3]])
        floor, region = support_region(p, edges, 0., .001)
        self.assertEqual(floor, 0.)
        self.assertAlmostEqual(polygon_margin(region, [0, .01]), .01)
        self.assertAlmostEqual(polygon_margin(region, [0, -.01]), -.01)

    def test_tilted_edge_is_not_a_full_footprint(self):
        p = np.array([[-.03, 0., .004], [.03, 0., .004], [-.03, .03, 0.], [.03, .03, 0.]])
        edges = np.array([[0, 1], [0, 2], [1, 3], [2, 3]])
        _, region = support_region(p, edges, 0., .001)
        self.assertLess(polygon_margin(region, [0, .015]), -.005)

    def test_catalog_scan_uses_five_three_dimensional_mass_hypotheses(self):
        import trimesh

        mesh = trimesh.creation.box([.06, .06, .31])
        mesh.apply_translation([0., 0., .155])
        case = scan(mesh, [(1, dict(origin_m=[0., .03, 0.], upright=[0., 0., 1.]))],
                    0., 0., np.array([[-.03, 0, 0], [.03, .06, .31]]))
        self.assertEqual(len(case["trials"][0]["contact_bands"][0]["com_margin_m"]), 5)
