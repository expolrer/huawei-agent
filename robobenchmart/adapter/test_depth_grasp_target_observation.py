import unittest

import numpy as np
import torch

from depth_grasp_target_observation import FEATURES, episode_features, frame_features
from train_depth_grasp_dit import DepthDiT, normalized_state


def frame():
    f=dict(head_depth_raw_mm=np.full((1,5,5),1000),head_mask=np.ones((1,5,5),dtype=bool),
           head_intrinsic_cv=np.array([[[100,0,2],[0,100,2],[0,0,1]]],dtype=float),
           head_cam2world_gl=np.eye(4)[None],wrist_cam2world_gl=np.eye(4)[None].copy())
    f["wrist_cam2world_gl"][0,:3,3]=[0.,0.,-.5]
    return f


class TargetObservationTest(unittest.TestCase):
    def test_head_observation_transforms_to_wrist_and_preserves_depth_units(self):
        f=frame()
        x=frame_features(f)
        np.testing.assert_allclose(x[:6],[0.,0.,1.,0.,0.,.5],rtol=0,atol=1e-7)
        np.testing.assert_array_equal(episode_features(f)[0],x)
        self.assertEqual(x[-1],1)

    def test_unknown_depth_is_separate_from_invalid_calibration_and_numeric_zero(self):
        f=frame()
        f["head_mask"][:]=False
        x=frame_features(f)
        state=dict(state=np.zeros((1,8),dtype=np.float32),slot_in_arm=np.eye(4)[None])
        stats=dict(state_mean=np.r_[np.ones(17+FEATURES-1),0],state_std=np.ones(17+FEATURES))
        np.testing.assert_array_equal(normalized_state(state,0,stats,x)[-FEATURES:],np.zeros(FEATURES))
        f["wrist_cam2world_gl"][0,0,0]=2.
        with self.assertRaisesRegex(ValueError,"proper rotation"):
            frame_features(f)

    def test_legacy_and_explicit_input_widths_remain_separate(self):
        self.assertEqual(DepthDiT().state[0].in_features,17)
        self.assertEqual(DepthDiT(state_size=17+FEATURES).state[0].in_features,27)

    def test_new_observations_do_not_change_shared_parameter_initialization(self):
        torch.manual_seed(123)
        standard=DepthDiT(width=16)
        following=torch.rand(3)
        torch.manual_seed(123)
        explicit=DepthDiT(width=16,state_size=17+FEATURES)
        torch.testing.assert_close(torch.rand(3),following,rtol=0,atol=0)
        for name,value in standard.state_dict().items():
            e=explicit.state_dict()[name]
            if name=="state.0.weight":
                torch.testing.assert_close(e[:,17:],torch.zeros_like(e[:,17:]),rtol=0,atol=0)
                e=e[:,:17]
            torch.testing.assert_close(value,e,rtol=0,atol=0)

    def test_explicit_depth_channels_are_trainable(self):
        torch.set_num_threads(1)
        model=DepthDiT(width=32,state_size=17+FEATURES)
        # The transformer conditioning head has zero initialization; the first
        # step updates its gates before gradients reach the input encoder.
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
        obs=torch.from_numpy(np.r_[np.zeros(17,dtype=np.float32),frame_features(frame())])[None]
        for _ in range(2):
            opt.zero_grad()
            y=model(torch.zeros(1,16,8),torch.tensor([5]),torch.zeros(1,4,96,96),torch.zeros(1,3,96,96),obs)
            self.assertEqual(tuple(y.shape),(1,16,8))
            y.square().mean().backward()
            opt.step()
        grad=model.state[0].weight.grad[:,17:]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()),0.)
