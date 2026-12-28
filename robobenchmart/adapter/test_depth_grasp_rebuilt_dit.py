import unittest

import torch

from train_depth_grasp_rebuilt_dit import denoised_from_velocity, prefix_objective


class RebuiltDepthDiTTest(unittest.TestCase):
    def test_velocity_conversion_stays_finite_at_zero_signal(self):
        clean=torch.tensor([[[1.,-2.],[.3,.7]]])
        noise=torch.tensor([[[2.,5.],[-.9,-.1]]])
        for a in (0.,1e-10,.25,1.):
            alpha=torch.tensor(a)
            noisy=alpha.sqrt()*clean+(1-alpha).sqrt()*noise
            v=alpha.sqrt()*noise-(1-alpha).sqrt()*clean
            torch.testing.assert_close(denoised_from_velocity(noisy,v,alpha),clean)

    def test_executed_prefix_ignores_padded_labels_and_has_gradient(self):
        clean=torch.ones((1,4,8))
        noise=torch.zeros_like(clean)
        alpha=torch.tensor(.25)
        valid=torch.tensor([[1.,1.,0.,0.]])
        noisy=alpha.sqrt()*clean
        v=-(1-alpha).sqrt()*clean
        wrong=v.clone()
        wrong[0,0,0]+=.7
        wrong[0,2:]=1000.
        wrong.requires_grad_(True)
        mse,prefix,_=prefix_objective(wrong,clean,noise,noisy,alpha,valid,prefix=3)
        self.assertGreater(float(prefix),0.)
        self.assertLess(float(mse),.035)
        (mse+prefix).backward()
        self.assertTrue(torch.isfinite(wrong.grad).all())
        self.assertEqual(float(wrong.grad[0,2:].abs().sum()),0.)
        self.assertGreater(float(wrong.grad[0,0,0].abs()),0.)
