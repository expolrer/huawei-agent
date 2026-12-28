import unittest

import numpy as np
import torch

from depth_grasp_transition_supervision import transition_loss, transition_mask


class TransitionSupervisionTest(unittest.TestCase):
    @staticmethod
    def data(ramp=False):
        phase=np.repeat(np.arange(4),[20,14,40,6])
        a=np.zeros((len(phase),8),dtype=np.float32)
        a[:,7]=np.where(phase==0,.65,-1.)
        if ramp:
            a[20:30,7]=np.linspace(.65,-1.,10)
        return phase,a

    def test_equal_causal_supervision_uses_only_real_prefix_targets(self):
        for ramp in (False,True):
            with self.subTest(ramp=ramp):
                phase,a=self.data(ramp)
                copy=a.copy()
                mask,onset=transition_mask(phase,a)
                self.assertEqual(onset,21 if ramp else 20)
                self.assertEqual(mask.shape,(len(a),6))
                starts,offsets=mask.nonzero()
                targets=starts+offsets
                self.assertEqual(np.sum(targets<onset),36)
                self.assertEqual(np.sum(targets>=onset),36)
                self.assertEqual(targets.min(),onset-6)
                self.assertEqual(targets.max(),onset+5)
                np.testing.assert_array_equal(a,copy)

    def test_refuses_an_opening_in_the_recorded_closing_window(self):
        phase,a=self.data(ramp=True)
        a[25,7]=1.
        with self.assertRaisesRegex(ValueError,"nonmonotone"):
            transition_mask(phase,a)

    def test_added_gradients_only_affect_selected_real_gripper_targets(self):
        restored=torch.full((2,16,8),.4,requires_grad=True)
        target=torch.zeros_like(restored)
        valid=torch.ones((2,16))
        selected=torch.zeros((2,6))
        selected[0,2:4]=1.
        valid[0,3]=0.
        loss,count=transition_loss(restored,target,valid,selected,1.)
        loss.backward()
        self.assertEqual(float(count),1.)
        self.assertEqual(int(torch.count_nonzero(restored.grad)),1)
        self.assertGreater(float(restored.grad[0,2,7]),0.)
        missing,count=transition_loss(restored,target,valid,torch.zeros_like(selected),1.)
        self.assertEqual((float(missing),float(count)),(0.,0.))
