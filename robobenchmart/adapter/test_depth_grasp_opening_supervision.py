import unittest

import numpy as np
import torch

from depth_grasp_opening_supervision import arm_hold_loss, opening_weights, verify_receipt
from train_depth_grasp_rebuilt_dit import cosine_schedule, main, run_epoch


class OpeningArmSupervisionTest(unittest.TestCase):
    def data(self):
        phase=np.repeat(np.arange(4),[16,4,5,2])
        state=np.zeros((len(phase),8),np.float32)
        action=state.copy()
        action[:16,7]=.6
        action[16:,7]=-1.
        return phase,state,action

    def test_target_weights_equalize_early_commands_without_label_changes(self):
        phase,state,action=self.data()
        saved=action.copy()
        weights=opening_weights(phase,state,action)
        target=np.arange(len(phase))[:,None]+np.arange(6)[None,:]
        np.testing.assert_allclose([weights[target==i].sum() for i in range(13)],[1.]*12+[0.])
        self.assertEqual(np.count_nonzero(weights),57)
        np.testing.assert_array_equal(action,saved)
        action[2,0]=.002
        with self.assertRaisesRegex(ValueError,"hold the measured arm"):
            opening_weights(phase,state,action)

    def test_auxiliary_gradient_never_targets_gripper_padding_or_other_ticks(self):
        restored=torch.ones((1,8,8),requires_grad=True)
        valid=torch.tensor([[1.,1.,0.,1.,1.,1.,1.,1.]])
        selected=torch.tensor([[0.,1.,1.,0.,0.,0.]])
        loss,n=arm_hold_loss(restored,torch.zeros_like(restored),valid,selected)
        loss.backward()
        self.assertEqual(float(n),1.)
        self.assertTrue(torch.all(restored.grad[0,1,:7]>0.))
        self.assertEqual(torch.count_nonzero(restored.grad).item(),7)
        empty,n=arm_hold_loss(restored,torch.zeros_like(restored),valid,torch.zeros_like(selected))
        self.assertEqual((float(empty),float(n)),(0.,0.))

    def test_receipt_cannot_add_or_omit_original_examples(self):
        records=[dict(job=dict(id=1),sha256="a")]
        result=[dict(episode=1,source_sha256="a",unique_hold_ticks=12,executed_prefix_positions=57)]
        verify_receipt(result,records)
        with self.assertRaisesRegex(ValueError,"original episodes"):
            verify_receipt(result+[dict(result[0],episode=2)],records)

    def test_auxiliary_epoch_hits_only_explicit_opening_mode(self):
        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value=torch.nn.Parameter(torch.full((1,8,8),.1))

            def forward(self,z,*_):
                return self.value.expand_as(z)

        model=FakeModel()
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        inputs=[torch.zeros(1)]*3+[torch.zeros(1,8,8),torch.ones(1,8),
                                   torch.tensor([[1.,.5,0.,0.,0.,0.]])]
        got=run_epoch(model,[inputs],cosine_schedule("cpu"),dict(action_std=np.ones(8,np.float32)),
                      "cpu",7,opt,opening_arm_supervision=True)
        self.assertEqual(got["opening_arm_weight"],1.5)
        self.assertGreater(got["opening_arm_huber"],0.)
        self.assertNotIn("transition_gripper_targets",got)
        self.assertEqual(int(opt.state[model.value]["step"].item()),1)
        with self.assertRaisesRegex(ValueError,"fixed late cohort"):
            main(None,None,None,opening_arm_supervision=True)
