import unittest

import numpy as np

from audit_depth_grasp_offline_ik import world_torso
from depth_grasp_offline_kinematics import ArmChain, pose, target_pose


class OfflineIKTest(unittest.TestCase):
    def test_axes_match_fetch_model(self):
        t=target_pose([1,2,3],[0,1,0],[1,0,0])
        np.testing.assert_array_equal(t[:3,2],[0,1,0])
        np.testing.assert_array_equal(t[:3,0],[0,0,1])
        self.assertAlmostEqual(np.linalg.det(t[:3,:3]),1.)

    def test_measured_lift_is_applied_in_rotated_base_frame(self):
        c=np.sqrt(.5)
        mount=pose([.1,0,.25],np.eye(3))
        t=world_torso(dict(base_xyz=[1,2,3],base_quat=[c,c,0,0],lift_m=.2),mount,np.array([0,0,1]))
        np.testing.assert_allclose(t[:3,3],[1.1,1.55,3.])

    def test_achievable_pose_does_not_require_moving_a_fixed_joint(self):
        names=["torso_lift_link",*[str(i) for i in range(7)],"gripper_link"]
        chain=[dict(name=b,parent=a,child=b,kind="fixed" if b=="gripper_link" else "revolute",
                    origin=dict(xyz=".1 0 0"),axis=dict(xyz="0 0 1"),
                    limits=dict(lower=-1.,upper=1.)) for a,b in zip(names,names[1:])]
        arm=ArmChain(chain)
        q=np.linspace(0,.3,7)
        res=arm.solve(arm.fk(q),q)
        self.assertTrue(res["solved"])
        self.assertEqual(len(res["q"]),7)
        self.assertAlmostEqual(res["position_error_mm"],0.)
