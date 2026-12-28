import unittest

import numpy as np

from wine_support_contact_screen29 import guide_surface, support_load
from wine_low_contact_span29 import rigid_anchor_goal, tangent_penetration


class SupportForceTest(unittest.TestCase):
    def test_tangent_plane_sign_checks_actual_tool_extent(self):
        cloud = np.array([[0., -.05, 0.], [0., .004, 0.], [1., -.03, 0.]])
        self.assertAlmostEqual(tangent_penetration(cloud, np.eye(4), np.zeros(3), np.array([0., 1., 0.])), .004)
        wrist = np.eye(4)
        wrist[1, 3] = -.010
        self.assertAlmostEqual(tangent_penetration(cloud, wrist, np.zeros(3), np.array([0., 1., 0.])), -.006)

    def test_wrist_candidate_preserves_loaded_material_point(self):
        before = np.eye(4)
        a = np.array([.02, .03, 0.])
        b = a + [0., 0., .1]
        c = a + [.1, 0., 0.]
        for spin in (-15., 0., 15.):
            wrist = rigid_anchor_goal(before, a, b, c, spin)
            np.testing.assert_allclose((wrist @ np.r_[a, 1.])[:3], a, atol=1e-12)
            np.testing.assert_allclose((wrist @ np.r_[b, 1.])[:3], c, atol=1e-12)

    def test_inward_normal_offsets_outward_tip_without_lifting(self):
        r = support_load(np.zeros(3), [0., -.05, .20], [0., -.025, .15], [0., 1., 0.], .7, 3.6)
        self.assertAlmostEqual(r["normal_force_n"], 1.15 * .7 * 9.81 * .05 / .15)
        self.assertAlmostEqual(r["deck_vertical_n"], .7 * 9.81)
        self.assertEqual(r["lateral_moment_nm"], 0.)

    def test_low_lever_and_large_side_force_are_rejected(self):
        params = (np.zeros(3), [0., -.05, .20])
        self.assertIsNone(support_load(*params, [0., -.025, .06], [0., 1., 0.], .7, 3.6))
        self.assertIsNone(support_load(*params, [0., -.025, .20], [.6, .8, 0.], .7, 3.6))

    def test_normal_is_compressive_and_follows_taper(self):
        from radial_pose import RadialProfile

        profile = RadialProfile(np.array([0., .1, .2]), np.array([.03, .02, .01]))
        p, n = guide_surface(profile, .1, -np.pi / 2)
        self.assertLess(p[1], 0.)
        self.assertGreater(n[1], .97)
        self.assertLess(n[2], 0.)
        self.assertAlmostEqual(np.linalg.norm(n), 1.)
