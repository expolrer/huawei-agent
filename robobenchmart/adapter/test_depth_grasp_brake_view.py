import unittest

import numpy as np

from depth_grasp_corrective_view import verify_brake_prefix


class BrakeViewTest(unittest.TestCase):
    def example(self):
        prepare = [dict(step=i+1,phase=0,completed_guard_step=True,contacts=[],
                        event=dict(held=False,target_neighbor_contact=False),
                        command_arm=[i*.01]*7,command_gripper=.7,measured_arm=[i*.01]*7,
                        measured_gripper=.04-i*.0001) for i in range(6)]
        data = dict(state=np.array([
            [*r["measured_arm"],r["measured_gripper"]] for r in prepare[1:]]),
            action=np.array([[*r["command_arm"],r["command_gripper"]] for r in prepare[2:]]),
            stamp_s=np.arange(5,dtype=np.float64)/20)
        return data,prepare,prepare[:2]

    def test_exact_policy_feedback_braking_and_suffix(self):
        data,prepare,policy = self.example()
        verify_brake_prefix(data,4,prepare,policy)

    def test_reject_swapped_contact_and_false_supervision(self):
        for part,index,column,value in (("state",0,7,.03),("state",2,7,.03),("state",4,7,.03),
                                        ("action",1,7,-.9),("action",2,3,.22)):
            data,prepare,policy = self.example()
            data[part][index,column]=value
            with self.subTest(part=part,index=index), self.assertRaises(ValueError):
                verify_brake_prefix(data,4,prepare,policy)

    def test_reject_timing_or_prefix_changes(self):
        data,prepare,policy = self.example()
        data["stamp_s"][1]+=.05
        with self.assertRaisesRegex(ValueError,"timed preparation"):
            verify_brake_prefix(data,4,prepare,policy)
        data,prepare,policy = self.example()
        policy=[*policy[:1],dict(policy[1],measured_gripper=.035)]
        with self.assertRaisesRegex(ValueError,"different policy prefix"):
            verify_brake_prefix(data,4,prepare,policy)
