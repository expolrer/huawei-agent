import unittest

from audit_depth_grasp_recovery_reach import compare_endpoint


def step(n,q,blocked=False):
    return dict(step=n,measured_arm=[q]+[0.]*6,measured_gripper=.04,
                measured_tcp_xyz=[q,0.,0.],measured_tcp_quat=[1.,0.,0.,0.],target_xyz=[.5,0.,0.],
                completed_guard_step=not blocked,contacts=[],event=dict(held=False,target_neighbor_contact=False))


class RecoveryReachTest(unittest.TestCase):
    def test_same_position_does_not_mean_same_velocity(self):
        ref=[step(1,.1),step(2,.2)]
        frames=[step(1,.19),step(2,.2),step(3,.2,blocked=True)]
        res=compare_endpoint(ref,frames)
        self.assertEqual(res["eligible_steps"],1)
        match=res["same_step"]
        self.assertEqual(match["joint_rms_rad"],0.)
        self.assertAlmostEqual(match["max_joint_speed_gap_rad_s"],1.8)
        self.assertEqual(match["tool_to_target_gap_mm"],0.)
