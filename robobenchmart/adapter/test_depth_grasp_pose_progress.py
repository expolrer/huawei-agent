import unittest

import numpy as np

from audit_depth_grasp_pose_progress import checked_preparation_labels, checked_successor, completed_prefix


class PoseProgressTest(unittest.TestCase):
    def test_preparation_labels_require_motion_and_observations_from_the_real_handoff(self):
        preceding=dict(measured_arm=[0.]*7,measured_gripper=.03)
        actual=dict(measured_arm=[.01]*7,measured_gripper=.03,command_arm=[.02]*7,command_gripper=.8,
                    phase=0,completed_guard_step=True,contacts=[],event=dict(held=False,target_neighbor_contact=False))
        episode=dict(state=np.array([[0.]*7+[.03],[.01]*7+[.03]]),action=np.array([[.02]*7+[.8]]*2),
                     phase=np.array([0,0]),stamp_s=np.array([0.,.05]))
        self.assertEqual(checked_preparation_labels(episode,[actual],preceding)["max_command_error"],0.)
        episode["action"][0,0]+=.01
        with self.assertRaisesRegex(ValueError,"physically replayed"):
            checked_preparation_labels(episode,[actual],preceding)

    def test_successor_requires_both_recorded_arm_continuity_and_same_unpicked_actor(self):
        vector=[0.]*7+[.03]
        before=dict(measured_arm=vector[:7],measured_gripper=vector[7])
        stock={"a":([0.,0.,0.],[1.,0.,0.,0.]),"b":([1.,0.,0.],[1.,0.,0.,0.])}
        start=dict(stock={"b":stock["b"]},arm=vector)
        row=checked_successor(start,before,vector,stock,["b"])
        self.assertEqual(row["entry_to_label"]["max_joint_rad"],0.)
        with self.assertRaisesRegex(ValueError,"same physical state"):
            checked_successor(start,before,[.1]+vector[1:],stock,["b"])
        with self.assertRaisesRegex(ValueError,"expected unpicked stock"):
            checked_successor(start,before,vector,stock,["a","b"])

    def test_completed_prefix_allows_active_tail_but_not_missing_receipts(self):
        plan=[{"actor":x} for x in ("a","b","c")]
        row={"actor":"a","accepted":False}
        self.assertEqual(list(completed_prefix(plan,[row])),[(plan[0],row)])
        with self.assertRaisesRegex(ValueError,"candidate order"):
            completed_prefix(plan,[row,{"actor":"c","accepted":True}])
        with self.assertRaisesRegex(ValueError,"candidate order"):
            completed_prefix(plan,[row,row])
