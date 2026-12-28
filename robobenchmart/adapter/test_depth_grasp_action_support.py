import unittest

import numpy as np

from audit_depth_grasp_action_support import command_budget, support


class ActionSupportTest(unittest.TestCase):
    def test_relative_zero_hold_and_real_prefix_not_padded(self):
        state=np.zeros((3,8),dtype=np.float32)
        state[:,:7]=1.0
        targets=state.copy()
        targets[1:,0]=1.1
        targets[:,7]=[1.,-.9,-1.]
        mean=np.zeros(8)
        scale=np.r_[[.05]*7,.4]
        absolute=support(state,targets,mean,scale,False)
        relative=support(state,targets,mean,scale,True)
        self.assertEqual(absolute["valid_targets"],6)
        self.assertEqual(absolute["arm_targets_outside"],6)
        self.assertEqual(absolute["hold_anchor_frames_outside"],3)
        self.assertTrue(absolute["first_command_outside"])
        self.assertFalse(relative["first_command_outside"])
        self.assertEqual(relative["arm_targets_outside"],0)
        self.assertEqual(relative["hold_anchor_frames_outside"],0)
        self.assertEqual(relative["gripper_targets_outside"],0)

    def test_correction_changes_cannot_hide_a_first_tick_discontinuity(self):
        state=np.zeros((3,8),dtype=np.float32)
        labels=state.copy()
        labels[:,0]=[.007,.014,.021]
        out=command_budget(state,labels,np.array([0,0,1]),20)
        self.assertEqual(out["speed_exceeded"],0)
        self.assertEqual(out["accel_exceeded"],1)
        self.assertEqual(out["accel_exceeded_by_phase"],[1,0,0,0])
        self.assertTrue(out["first_tick_exceeded"])
        labels[:,0]=[.00625,.0125,.01875]
        self.assertFalse(command_budget(state,labels,np.array([0,0,1]),20)["first_tick_exceeded"])
