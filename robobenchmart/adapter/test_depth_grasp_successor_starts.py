import unittest

import numpy as np

from audit_depth_grasp_successor_starts import (audit, carried_state, closure, grasp_transition, matched_prefix_motion,
                                              nearest_start, pose_gap)


class SuccessorStartTest(unittest.TestCase):
    def test_pose_audit_requires_its_own_isolated_cohort(self):
        with self.assertRaisesRegex(ValueError,"isolated pose"):
            audit(None,None,pose="pose")
        with self.assertRaisesRegex(ValueError,"isolated pose"):
            audit(None,None,pose="pose",late="late",successor="successor")

    def test_stock_translation_and_quaternion_sign_are_separate(self):
        p=pose_gap(([0.,0.,0.],[1.,0.,0.,0.]),([.001,0.,0.],[-1.,0.,0.,0.]))
        self.assertEqual(p,dict(translation_mm=1.,rotation_deg=0.))
        q=np.array([np.cos(.25),np.sin(.25),0.,0.])
        self.assertAlmostEqual(pose_gap(([0.]*3,[1.,0.,0.,0.]),([0.]*3,q))["rotation_deg"],np.degrees(.5))

    def test_arm_distance_does_not_confuse_the_gripper_unit_with_joint_angles(self):
        r=nearest_start([0.]*7+[.04],[("other",[.10]*7+[.04]),("near",[.01]*7+[.01])])
        self.assertEqual(r["reference_actor"],"near")
        self.assertAlmostEqual(r["rms_rad"],.01)
        self.assertAlmostEqual(r["gripper_gap_mm"],30.)
        self.assertEqual(carried_state([0.]*8,[0.]*8),dict(max_joint_rad=0.,gripper_gap_mm=0.))

    def test_first_close_excludes_guard_rejection(self):
        evidence=dict(step=1,completed_guard_step=False,event=dict(held=False),command_gripper=-.9,
                      measured_tcp_xyz=[0.,0.,0.],target_xyz=[.025,0.,0.])
        first=closure([evidence,dict(evidence,step=2,completed_guard_step=True)])
        self.assertEqual(first,dict(step=2,tcp_to_target_origin_mm=25.,observed_holding=False))

    def test_motion_comparison_separates_offset_and_never_counts_rejected_steps(self):
        a=[dict(measured_arm=[i*.01]*7,completed_guard_step=True,contacts=[]) for i in range(60)]
        b=[dict(x,measured_arm=[y+.2 for y in x["measured_arm"]]) for x in a]
        b[40]["completed_guard_step"]=False
        got=matched_prefix_motion(a,b,[0.]*8,[.2]*7+[0.])
        self.assertEqual(set(got),{12})
        self.assertAlmostEqual(got[12]["measured_absolute_mae_rad"],.2)
        self.assertAlmostEqual(got[12]["measured_start_relative_mae_rad"],0.)

        for step,x in enumerate(b):
            x["measured_arm"][0]+=.001*step
        got=matched_prefix_motion(a,b,[0.]*8,[.2]*7+[0.])
        self.assertAlmostEqual(got[12]["measured_start_relative_mae_rad"],.0055/7)

    def test_gripper_switch_from_intermittent_hold_to_sustained_withdrawal(self):
        trace=[dict(step=i,completed_guard_step=True,contacts=[],phase=0 if i<9 else 2,
                    event=dict(held=i>=3,target_neighbor_contact=False),command_gripper=.6 if i<6 else -.95)
               for i in range(1,11)]
        result=grasp_transition(trace)
        self.assertEqual(result["first_held_step"],3)
        self.assertEqual(result["first_strong_close_step"],6)
        self.assertEqual(result["first_confirmed_hold_step"],8)
        self.assertEqual(result["first_held_withdrawal_step"],9)
        trace[4]["event"]["target_neighbor_contact"]=True
        trace[6]["completed_guard_step"]=False
        result=grasp_transition(trace)
        self.assertEqual(result["observed_held_steps"],4)
        self.assertEqual(result["maximum_consecutive_clean_held_steps"],2)
        self.assertEqual(result["first_unguarded_or_unobserved_step"],7)
        self.assertIsNone(result["first_confirmed_hold_step"])
        self.assertIsNone(result["first_held_withdrawal_step"])
