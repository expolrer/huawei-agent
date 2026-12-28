import unittest

import numpy as np

from audit_depth_grasp_target_comotion import follows_tool


class TargetComotionTest(unittest.TestCase):
    def test_requires_motion_of_the_masked_target_and_does_not_guess_when_occluded(self):
        tcp=np.zeros((6,3))
        tcp[:,0]=np.linspace(0,.02,6)
        quat=np.tile([1.,0.,0.,0.],(6,1))
        target=tcp+np.array([0.,.03,0.])
        self.assertTrue(follows_tool(target,tcp,quat))
        self.assertFalse(follows_tool(np.repeat(target[:1],6,axis=0),tcp,quat))
        self.assertFalse(follows_tool(target,tcp,np.zeros_like(quat)))
        target[1]=np.nan
        self.assertFalse(follows_tool(target,tcp,quat))

    def test_no_attachment_claim_if_tool_and_object_are_both_stationary(self):
        tcp=np.zeros((6,3))
        quat=np.tile([1.,0.,0.,0.],(6,1))
        self.assertFalse(follows_tool(tcp+.02,tcp,quat))
