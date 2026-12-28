import copy
import unittest

import numpy as np
import torch
from unittest.mock import patch

from depth_grasp_confirmed_hold_supervision import HOLD_TICKS, hold_weights, match_hold_labels
from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy, cosine_schedule, main, run_epoch


class ConfirmedHoldSupervisionTest(unittest.TestCase):
    @staticmethod
    def example():
        frames = [dict(step=i+1,command_arm=[.20]*7,command_gripper=-1.,contacts=[],
                       completed_guard_step=True,event=dict(held=i>=3,target_neighbor_contact=False)) for i in range(22)]
        action = np.asarray([x["command_arm"]+[x["command_gripper"]] for x in frames],dtype=np.float32)
        return frames, action

    def test_timestamps_align_even_with_independently_verified_extra_prefix(self):
        frames, actions = self.example()
        with_opening = np.vstack((np.zeros((5,8)),actions)).astype(np.float32)
        self.assertEqual(match_hold_labels(frames,actions),9)
        self.assertEqual(match_hold_labels(frames,with_opening),14)
        changed = with_opening.copy()
        changed[14,7]=-.8
        with self.assertRaisesRegex(ValueError,"exact synchronized"):
            match_hold_labels(frames,changed)

    def test_guard_or_neighbor_contact_invalidates_original_hold_window(self):
        frames, actions = self.example()
        for key in ("completed_guard_step","target_neighbor_contact"):
            modified=copy.deepcopy(frames)
            if key=="completed_guard_step":
                modified[10][key]=False
            else:
                modified[10]["event"][key]=True
            with self.assertRaisesRegex(ValueError,"immediately after confirmation"):
                match_hold_labels(modified,actions)

    def test_prefix_weights_conserve_eight_ticks_and_never_use_prehold_observations(self):
        first=9
        weights=hold_weights(22,first)
        self.assertEqual(np.count_nonzero(weights),33)
        self.assertFalse(weights[:first].any())
        self.assertFalse(weights[first+HOLD_TICKS:].any())
        for tick in range(first, first+HOLD_TICKS):
            total=sum(weights[i,tick-i] for i in range(first,tick+1) if tick-i<weights.shape[1])
            self.assertAlmostEqual(float(total),1.,places=6)

    def test_confirmed_hold_auxiliary_updates_arm_path_not_gripper_weighting(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value=torch.nn.Parameter(torch.full((1,8,8),.1))

            def forward(self,z,*_):
                return self.value.expand_as(z)

        m=Model()
        opt=torch.optim.AdamW(m.parameters())
        batch=[torch.zeros(1)]*3+[torch.zeros(1,8,8),torch.ones(1,8),torch.tensor([[1.,.5,0.,0.,0.,0.]])]
        stats=run_epoch(m,[batch],cosine_schedule("cpu"),dict(action_std=np.ones(8,np.float32)),"cpu",7,opt,
                        confirmed_hold_supervision=True)
        self.assertEqual(stats["confirmed_hold_weight"],1.5)
        self.assertGreater(stats["confirmed_hold_arm_huber"],0.)
        self.assertNotIn("transition_gripper_targets",stats)
        self.assertEqual(int(opt.state[m.value]["step"]),1)
        with self.assertRaisesRegex(ValueError,"unchanged post-retirement cohort"):
            main(None,None,None,confirmed_hold_supervision=True)

    def test_confirmed_hold_checkpoint_requires_its_bound_receipt(self):
        from depth_grasp_confirmed_hold_supervision import CONFIRMED_HOLD_SUPERVISION
        from depth_grasp_opening_supervision import COEFFICIENT
        checkpoint=dict(protocol="rebuilt_sequence_v_prediction_prefix_supervision_v1",rebuilt_manifest_sha256="base",
                        fully_trained=True,aligned_training_view_sha256="aligned",corrective_training_view_sha256="early",
                        late_corrective_training_view_sha256="late",next_row_training_view_sha256="next",
                        confirmed_hold_supervision=CONFIRMED_HOLD_SUPERVISION,confirmed_hold_loss_coefficient=COEFFICIENT,
                        confirmed_hold_sources_sha256="hold")
        with patch("train_depth_grasp_rebuilt_dit.torch.load",return_value=checkpoint):
            for expected in (None,"wrong"):
                with self.assertRaisesRegex(ValueError,"exact rebuilt scene"):
                    RebuiltDiTPolicy("dummy","cpu","base","aligned","early",expected_late_corrective_view="late",
                                     expected_next_row_view="next",expected_confirmed_hold_sources=expected)
