import unittest

import numpy as np

from audit_depth_grasp_approach_timing import compare_approaches, project_approach


class ApproachTimingTest(unittest.TestCase):
    def test_shift_explains_a_copy_of_the_teacher_path(self):
        expert = np.repeat(np.arange(12, dtype=float)[:, None], 7, axis=1)
        matches = compare_approaches(expert, expert[3:9])
        self.assertEqual(matches["expert_shift_steps"], 3)
        self.assertEqual(matches["best_shifted_mae_rad"], 0.)
        self.assertEqual(matches["outside_expert_approach_by_joint_rad"], [0.] * 7)

    def test_path_error_survives_the_best_possible_shift(self):
        expert = np.zeros((10, 7))
        candidate = np.zeros((7, 7))
        candidate[2:4, 5] = .25
        mismatch = compare_approaches(expert, candidate)
        self.assertGreater(mismatch["best_shifted_mae_rad"], 0.)
        self.assertEqual(mismatch["outside_expert_approach_by_joint_rad"][5], .25)
        with self.assertRaises(ValueError):
            compare_approaches(expert, np.full((5, 7), np.nan))

    def test_projection_separates_a_delayed_approach_from_a_different_joint_path(self):
        expert=np.zeros((12,7))
        expert[3:,0]=np.arange(9)*.02
        predicted=expert[np.maximum(0,np.arange(11)-3)].copy()
        result=project_approach(expert,predicted)
        self.assertAlmostEqual(result["nearest_path_rms_rad"],0.)
        self.assertGreater(result["same_step_rms_rad"],0.)
        self.assertLess(result["projected_arc_at_last_step_rad"],result["expert_arc_at_last_step_rad"])
        predicted[:,1]=.02
        off=project_approach(expert,predicted)
        self.assertAlmostEqual(off["nearest_path_rms_rad"],.02/np.sqrt(7.))

    def test_projection_handles_repeated_opening_without_false_progress(self):
        result=project_approach(np.zeros((12,7)),np.zeros((6,7)))
        self.assertEqual(result["projected_arc_at_last_step_rad"],0.)
        self.assertEqual(result["backward_projected_steps"],0)

    def test_rollback_boundary_is_the_first_issued_step_in_new_chunk(self):
        ref=np.zeros((12,7))
        ref[:,0]=np.arange(12)*.01
        trajectory=ref[[0,1,2,3,4,5,4,5,6,5]].copy()
        zones=project_approach(ref,trajectory,replan_chunk=6)["replan_backwards"]
        self.assertEqual(zones["boundary"]["intervals"],1)
        self.assertEqual(zones["within"]["intervals"],8)
        for key in ("boundary","within"):
            self.assertEqual(zones[key]["steps_at_least_1mrad"],1)
            self.assertAlmostEqual(zones[key]["travel_rad"],.01)
