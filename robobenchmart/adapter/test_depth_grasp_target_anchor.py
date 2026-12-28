import unittest

import numpy as np

from depth_grasp_target_anchor import anchor_from_mask, fit_offsets, predict_offset, world_goal


class TargetAnchorTest(unittest.TestCase):
    def setUp(self):
        self.depth=np.full((5,5),800,np.uint16)
        self.mask=np.ones((5,5),bool)
        self.k=np.array([[100.,0.,2.],[0.,100.,2.],[0.,0.,1.]])
        self.pose=np.eye(4)

    def test_anchored_goal_follows_camera_translation_and_convention(self):
        center,shape,_,_=anchor_from_mask(self.depth,self.mask,self.k,self.pose)
        np.testing.assert_allclose(center,[0.,0.,.8])
        model=fit_offsets([shape]*3,[[.01,.02,-.05]]*3)
        base=world_goal(model,self.depth,self.mask,self.k,self.pose)
        np.testing.assert_allclose(base,[.01,-.02,-.75])
        offset=np.array([.115,-.02,.01])
        self.pose[:3,3]=offset
        np.testing.assert_allclose(world_goal(model,self.depth,self.mask,self.k,self.pose)-base,offset)

    def test_reject_invalid_depth_camera_and_far_outside_shape_training(self):
        self.depth[:3]=0
        with self.assertRaisesRegex(ValueError,"not visible"):
            anchor_from_mask(self.depth,self.mask,self.k,self.pose)
        model=fit_offsets([[.04,.08,.01]]*3,[[.01,.02,-.05]]*3)
        with self.assertRaisesRegex(ValueError,"outside"):
            predict_offset(model,np.array([.4,.8,.1]))
        self.pose[0,0]=-1.
        with self.assertRaisesRegex(ValueError,"rotation"):
            anchor_from_mask(self.depth,self.mask,self.k,self.pose)
