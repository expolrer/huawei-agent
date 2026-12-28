import unittest

import numpy as np
import torch

from audit_depth_grasp_plan_overlap import aligned_noise, overlap_metrics


class PlanOverlapTest(unittest.TestCase):
    def test_compares_two_predictions_for_identical_future_times(self):
        expert=np.ones((6,8))*.2
        before=np.zeros((16,8))
        before[6:12]=expert
        after=np.zeros((16,8))
        after[:6]=expert
        after[:6,0]+=.07
        scores=overlap_metrics(before,after,expert,np.zeros(8))
        self.assertEqual(scores["tail_arm_mae_rad"],0.)
        self.assertAlmostEqual(scores["fresh_arm_mae_rad"],.01)
        self.assertAlmostEqual(scores["fresh_replaces_tail_arm_mae_rad"],.01)

    def test_no_progress_fraction_for_nearly_stationary_label(self):
        prev=np.zeros(8)
        data=np.zeros((16,8))
        scores=overlap_metrics(data,data,data[:6],prev)
        self.assertNotIn("tail_signed_progress_ratio",scores)
        self.assertNotIn("fresh_signed_progress_ratio",scores)
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            overlap_metrics(data[:6],data,data[:6],prev)

    def test_reuses_noise_only_at_identical_future_ticks(self):
        first=torch.arange(128).reshape(1,16,8)
        fresh=first+128
        z=aligned_noise(first,fresh)
        torch.testing.assert_close(z[:,:10],first[:,6:])
        torch.testing.assert_close(z[:,10:],fresh[:,10:])
        self.assertEqual(int(first[0,0,0]),0)
