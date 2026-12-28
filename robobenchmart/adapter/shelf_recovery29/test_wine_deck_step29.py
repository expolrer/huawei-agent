import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import trimesh

from wine_deck_step29 import (
    constant_pitch_target, depth_motion_at_anchor, lateral_prefix_variant, lowest_on_deck, pose_on_deck,
    reproduce_inward_route, return_pose, timed_prefix,
)


class DeckStepTest(unittest.TestCase):
    def test_constant_pitch_push_never_rotates_or_crosses_submillimetre_bound(self):
        mesh = trimesh.creation.cylinder(radius=.036, height=.20)
        mesh.apply_translation((0., 0., .10))
        p = np.eye(4)
        q = constant_pitch_target(mesh, p, -.08, .0006)
        np.testing.assert_array_equal(q[:3, :3], p[:3, :3])
        self.assertAlmostEqual(q[1, 3] - p[1, 3], .0006)
        with self.assertRaises(ValueError):
            constant_pitch_target(mesh, p, -.08, .0015)

    def test_trim_uses_shelf_x_preserves_start_and_limits_bias(self):
        checker = SimpleNamespace(start=np.zeros(9), indices=np.arange(7),
                                  scene=SimpleNamespace(plan_from_slot=np.eye(4)))
        commands = np.zeros((5, 7))
        progress = np.linspace(.1, .5, len(commands))
        with patch("wine_deck_step29.solve_palm_translation", side_effect=lambda c, d, **kw: np.r_[d, np.zeros(4)]):
            path = lateral_prefix_variant(checker, commands, progress, .00016, .05)
        np.testing.assert_allclose(path[:, 0], progress / progress[-1] * .00016)
        np.testing.assert_array_equal(path[:, 1:], commands[:, 1:])
        np.testing.assert_array_equal(checker.start, np.zeros(9))
        with self.assertRaises(ValueError):
            lateral_prefix_variant(checker, commands, progress, .00021, .05)

    def test_unexpected_obstacle_cannot_be_used_as_a_reproduced_route(self):
        result = dict(completed_nodes=26, first_unverified_node=27, final_pitch_deg=1., advance_m=.03,
                      rejection=dict(contacts=[dict(obstacle="second bottle")]), support_margin_paths_m=[[.0, .01]])
        self.assertTrue(reproduce_inward_route(result, result))
        different = dict(result, rejection=dict(contacts=[dict(obstacle="adjacent row")]))
        self.assertFalse(reproduce_inward_route(different, result))

    def test_less_pitch_correction_keeps_high_palm_point_moving_inward(self):
        mesh = trimesh.creation.cylinder(radius=.033, height=.31, sections=24)
        mesh.apply_translation((0., 0., .155))
        p = np.eye(4)
        for _ in range(16):
            p = pose_on_deck(mesh, p, -.03, .0001, .4, 1.)
        full = [return_pose(mesh, p, -.03, .0303, u) for u in np.linspace(0., 1., 31)]
        partial = [return_pose(mesh, p, -.03, .0303, u, final_pitch_deg=1.5) for u in np.linspace(0., 1., 31)]
        anchor = np.array([0., -.015, .289])
        self.assertLess(depth_motion_at_anchor(full, anchor)[-1], 0.)
        self.assertTrue(np.all(np.diff(depth_motion_at_anchor(partial, anchor)) > .00004))

    def test_prefix_timing_matches_arm_and_object_progress_at_each_command(self):
        route = np.zeros((3, 7))
        route[1:, 0] = [.006, .012]
        commands, progress = timed_prefix(route, .05)
        np.testing.assert_allclose(commands[:, 0], progress * .18, atol=1e-12)
        self.assertTrue(np.all(np.diff(progress) > 0.))
        self.assertAlmostEqual(progress[-1], 2. / 30.)
        with self.assertRaises(ValueError):
            timed_prefix(np.zeros((4, 7)), .05)

    def test_return_route_restores_pitch_and_preserves_the_support_height(self):
        mesh = trimesh.creation.cylinder(radius=.033, height=.30, sections=24)
        mesh.apply_translation((0., 0., .15))
        start = pose_on_deck(mesh, np.eye(4), -.02, .001, .4, 1.)
        restored = return_pose(mesh, start, -.02, .03, 1.)
        np.testing.assert_allclose(restored[:3, :3], np.eye(3), atol=1.e-12)
        self.assertAlmostEqual(restored[1, 3] - start[1, 3], .03)
        self.assertAlmostEqual(lowest_on_deck(mesh, restored, -.02), lowest_on_deck(mesh, start, -.02))

    def test_combined_step_starts_at_live_pose_and_preserves_contact_height(self):
        mesh = trimesh.creation.cylinder(radius=.033, height=.30, sections=24)
        mesh.apply_translation((0., 0., .15))
        p = np.eye(4)
        p[1, 3] = -.0135
        front = 0.
        start = pose_on_deck(mesh, p, front, .002, .4, 0.)
        out = pose_on_deck(mesh, p, front, .002, .4, 1.)
        np.testing.assert_allclose(start, p, atol=1.e-12)
        self.assertAlmostEqual(out[1, 3] - p[1, 3], .002)
        self.assertAlmostEqual(lowest_on_deck(mesh, out, front), lowest_on_deck(mesh, p, front))
        self.assertAlmostEqual(float(np.rad2deg(np.arcsin(out[1, 2]))), .4)

    def test_bad_step_cannot_enlarge_the_motion_window(self):
        for slide, tilt in ((.004, 0.), (.002, .8), (0., 0.)):
            with self.assertRaises(ValueError):
                pose_on_deck(None, np.eye(4), 0., slide, tilt, .5)
