import unittest

import numpy as np

from audit_depth_grasp_connected_ik import connected
from depth_grasp_offline_kinematics import pose


class LinearTestArm:
    bounds=np.tile([-1.,1.],(7,1))

    def __init__(self,jump=False):
        self.jump=jump
        self.calls=0

    def solve(self,target,q,*,allow_neutral=True):
        if allow_neutral:
            raise AssertionError("Cannot restart branch continuation from a neutral seed")
        self.calls+=1
        result=np.zeros(7)
        result[0]=target[1,3]
        if self.jump and self.calls==2:
            result[1]=.3
        return dict(solved=True,q=result.tolist())

    def fk(self,q):
        return pose([0,q[0],0],np.eye(3))


class ConnectedIKTest(unittest.TestCase):
    def run_path(self,arm):
        return connected(arm,np.eye(4),np.eye(4),pose([0,.155,0],np.eye(3)),np.zeros(7))

    def test_retimes_nine_nodes_and_rechecks_midpoints(self):
        arm=LinearTestArm()
        r=self.run_path(arm)
        self.assertEqual(arm.calls,9)
        self.assertEqual(r["status"],"kinematics_only")
        self.assertLessEqual(r["peak_velocity_rad_s"],.65)
        self.assertLessEqual(r["peak_acceleration_rad_s2"],1.75)
        self.assertAlmostEqual(r["insertion_q"][-1][0],.155)
        self.assertLess(r["max_tcp_translation_mm"],1e-5)

    def test_each_reachable_waypoint_does_not_prove_connected_branch(self):
        result=self.run_path(LinearTestArm(jump=True))
        self.assertEqual(result["status"],"ik_branch_jump")
        self.assertEqual(result["branch_node"],1)

    def test_inward_seed_is_not_assumed_to_be_at_the_tip(self):
        arm=LinearTestArm()
        result=connected(arm,np.eye(4),np.eye(4),pose([0,.155,0],np.eye(3)),
                         np.zeros(7),outward=False)
        self.assertEqual(arm.calls,9)
        self.assertEqual(result["status"],"kinematics_only")
        self.assertAlmostEqual(result["entry_q"][0],0.)
        self.assertAlmostEqual(result["insertion_q"][-1][0],.155)
