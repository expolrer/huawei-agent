import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from wrist_pad_centering import center_consensus, fit_lateral_samples
from full_shelf_recipe_close96 import checked_open_center, screen_open_centering, verify_preclose_pads
from recovery import Rejected


class WristPadCenteringTest(unittest.TestCase):
    def rows(self, xs):
        return [dict(status="fitted", lateral_offset_m=x, camera_origin_slot_m=[.04*i, 0., 0.])
                for i, x in enumerate(xs)]

    def test_range_bias_does_not_become_lateral_motion(self):
        dots = np.linspace(-.95, .95, 120)
        residual = -.00032 * dots - .0011
        residual[::17] += .0009
        fit = fit_lateral_samples(dots, residual)
        self.assertEqual(fit["status"], "fitted")
        self.assertAlmostEqual(fit["lateral_offset_m"], -.00032, delta=.00004)
        self.assertAlmostEqual(fit["uniform_bias_m"], -.0011, delta=.00007)

    def test_one_sided_view_is_not_a_centering_measurement(self):
        row = fit_lateral_samples(np.linspace(.1, 1., 100), np.zeros(100))
        self.assertEqual(row["status"], "insufficient_radial_coverage")

    def test_repeated_estimate_proposes_only_a_small_partial_correction(self):
        rows = self.rows((-.0004, -.00058, -.00029))
        result = center_consensus(rows)
        self.assertEqual(result["status"], "centering_proposed")
        self.assertAlmostEqual(result["proposed_m"], -.000145)

    def test_conflicting_or_weak_frames_do_not_propose_motion(self):
        for xs in ((-.0004, .0003, -.00029), (-.0004, -.00002, -.00029), (-.0008, -.00031, -.00029)):
            self.assertEqual(center_consensus(self.rows(xs))["proposed_m"], 0.)

    def test_duplicate_view_does_not_supply_independent_depth(self):
        rows = self.rows((-.0004, -.00058, -.00029))
        rows[1]["camera_origin_slot_m"] = rows[0]["camera_origin_slot_m"]
        self.assertEqual(center_consensus(rows)["proposed_m"], 0.)

    def test_open_correction_requires_aligned_camera_and_complete_geometry(self):
        palm = SimpleNamespace(to_transformation_matrix=lambda: np.eye(4))
        fk = SimpleNamespace(compute_forward_kinematics=lambda _: None, get_link_pose=lambda _: palm)
        pp = SimpleNamespace(pinocchio_model=fk, move_group_link_id=0)
        checker = SimpleNamespace(start=np.zeros(9), indices=np.arange(7), pp=pp,
                                  scene=SimpleNamespace(plan_from_slot=np.eye(4)))
        with patch("full_shelf_recipe_close96.palm_lateral_shift", return_value=(np.eye(4), np.full(7, .001))) as solve, \
             patch("full_shelf_recipe_close96.verify_open_replay", return_value=[24, 24, 24]) as sweep:
            with self.assertRaises(Rejected):
                checked_open_center(checker, np.eye(4), [1., 0., 0.], -.00015, .05)
            sweep.assert_not_called()
            path, evidence = checked_open_center(checker, np.eye(4), [0., -1., 0.], -.00015, .05)
            solve.assert_called_once_with(checker, .00015)
            self.assertEqual(evidence["collision_samples"], [24, 24, 24])
            self.assertEqual(len(path), 12)
            sweep.side_effect = Rejected("target in open sweep")
            with self.assertRaises(Rejected):
                checked_open_center(checker, np.eye(4), [0., 1., 0.], -.00015, .05)

    def test_only_checked_bounded_correction_is_returned(self):
        checker = SimpleNamespace(start=np.zeros(9), indices=np.arange(7))
        path = np.ones((3, 7)) * .001
        result = dict(proposed_m=-.00014)
        with patch("full_shelf_recipe_close96.checked_open_center", return_value=(path, {})) as open_check, \
             patch("full_shelf_recipe_close96.verify_preclose_pads", side_effect=[Rejected("finger"), []]) as pad_check:
            _, distance, _ = screen_open_centering(checker, np.eye(4), np.array([0., 1., 0.]), .033, .05, result)
            self.assertAlmostEqual(distance, -.00007)
            self.assertEqual([row["status"] for row in result["preclose_trials"]], ["rejected", "checked"])
            self.assertEqual(open_check.call_count, 2)
            self.assertEqual(pad_check.call_args.kwargs["step_m"], .00015)
            np.testing.assert_allclose(pad_check.call_args.args[2][:7], path[-1])

    def test_closure_diagnostics_preserve_conflict_and_restore_open_pose(self):
        palm = SimpleNamespace(to_transformation_matrix=lambda: np.eye(4))
        fk = SimpleNamespace(compute_forward_kinematics=lambda _: None, get_link_pose=lambda _: palm)
        poses = []

        def pad_contact(pose, arm, radius, *, max_jaw_step_m, observe_contact):
            self.assertAlmostEqual(max_jaw_step_m, .00015)
            poses.append(pose)
            if len(poses) == 2:
                observe_contact(dict(fingertip=True, depth_m=.0032, sample=19, pair=["left", "can"]))
                raise Rejected("finger")
            return dict(sampled_jaw_positions=15)

        checker = SimpleNamespace(start=np.zeros(9), place=lambda a, q: poses.append(a), pad_contact=pad_contact,
                                  pp=SimpleNamespace(pinocchio_model=fk, move_group_link_id=0),
                                  scene=SimpleNamespace(plan_from_slot=np.eye(4)))
        evidence = []
        with self.assertRaises(Rejected):
            verify_preclose_pads(checker, np.eye(4), checker.start, .033, step_m=.00015, diagnostics=evidence)
        self.assertEqual([row["status"] for row in evidence], ["bilateral_pads", "rejected"])
        self.assertEqual(evidence[-1]["first_conflict"]["sample"], 19)
        np.testing.assert_allclose(poses[-1], np.eye(4))
