import unittest

import numpy as np

from audit_depth_grasp_pose_coverage import pose_coverage


def frame(i,p,rotation,g,held=False):
    return dict(step=i,measured_tcp_xyz=p,target_xyz=[0.,0.,0.],measured_tcp_quat=rotation,
                command_gripper=g,completed_guard_step=True,event=dict(held=held),contacts=[])


class PoseCoverageAuditTest(unittest.TestCase):
    def test_nearest_position_is_not_a_matching_grasp_pose(self):
        reference=[frame(i,[0.,0.,0.],[1.,0.,0.,0.],-1.,True) for i in range(1,7)]
        live=[frame(1,[0.,0.,0.],[.97,.243,0.,0.],.5),frame(2,[0.,-.1,0.],[-1.,0.,0.,0.],-1.)]
        got=pose_coverage(reference,live,np.eye(4))
        self.assertEqual(got["diagnostic_status"],"near_position_orientation_unmatched")
        self.assertEqual(got["first_strong_close"]["offset_shelf_mm"],[0.,-100.,0.])
        self.assertEqual(got["first_strong_close"]["orientation_error_deg"],0.)

    def test_closure_must_occur_on_a_frame_matching_both_pose_components(self):
        reference=[frame(i,[0.,0.,0.],[1.,0.,0.,0.],-1.,True) for i in range(1,7)]
        live=[frame(1,[.01,0.,0.],[1.,0.,0.,0.],.6),frame(2,[.04,0.,0.],[1.,0.,0.,0.],-1.)]
        got=pose_coverage(reference,live,np.eye(4))
        self.assertEqual(got["diagnostic_status"],"near_pose_without_strong_close")
        self.assertEqual(got["steps_near_both"],1)
