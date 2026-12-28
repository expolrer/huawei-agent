import unittest
import numpy as np

from audit_depth_grasp_preclose_labels import close_samples


class PrecloseLabelTest(unittest.TestCase):
    def recording(self):
        grip = np.r_[np.full(8,.7),np.full(3,-1.)]
        finger = np.r_[np.full(9,.04),np.full(2,.03)]
        data = dict(phase=np.r_[np.zeros(8,int),np.ones(3,int)],stamp_s=np.arange(11)*.05,
                    state=np.c_[np.zeros((11,7)),finger],action=np.c_[np.zeros((11,7)),grip])
        trace = [
            dict(step=i+1,command_arm=[0.]*7,command_gripper=float(g),measured_arm=[0.]*7,
                 measured_gripper=float(finger[min(i+1,10)]),phase=int(data["phase"][i]),
                 completed_guard_step=True,contacts=[],measured_tcp_xyz=[0,0,0],target_xyz=[0,0,0],
                 event=dict(held=i>=8,target_neighbor_contact=False))
            for i,g in enumerate(grip)
        ]
        return data,trace

    def test_first_close_labels_use_open_pre_command_observation(self):
        data,trace = self.recording()
        result = close_samples(data,trace)
        frames = result["observations"]
        self.assertEqual(len(frames),7)
        self.assertEqual(frames[-1]["command_step"],9)
        self.assertEqual(frames[-1]["after_feedback_step"],8)
        self.assertEqual(frames[-1]["single_finger_m"],.04)
        self.assertEqual(result["diagnostic_post_command_finger_m"],.03)

    def test_misaligned_feedback_cannot_be_relabelled(self):
        data,trace = self.recording()
        data["state"][8,7] = .03
        with self.assertRaises(ValueError):
            close_samples(data,trace)

    def test_prealready_held_or_neighbor_contact_fails_admission(self):
        for field in ("held","target_neighbor_contact"):
            data,trace = self.recording()
            trace[7]["event"][field] = True
            with self.subTest(field=field), self.assertRaises(ValueError):
                close_samples(data,trace)
