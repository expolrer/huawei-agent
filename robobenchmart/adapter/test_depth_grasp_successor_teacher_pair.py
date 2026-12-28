import unittest

import numpy as np

from audit_depth_grasp_successor_teacher_pair import input_contrast, score_prefix, target_pose_plateau


class SuccessorTeacherPairTest(unittest.TestCase):
    def test_score_ignores_unexecuted_predictions_and_distinguishes_errors(self):
        labels=np.zeros((6,8))
        labels[:,7]=[.7,.7,.7,-1.,-1.,-1.]
        predicted=np.zeros((32,8))
        predicted[:6,7]=[.7,.7,-.9,.1,-.7,-1.2]
        predicted[6:]=np.nan
        result=score_prefix(predicted,labels)
        self.assertEqual(result["predicted_close_on_expected_open_ticks"],1)
        self.assertEqual(result["predicted_open_on_full_close_ticks"],1)
        self.assertEqual(result["predicted_strong_close_on_full_close_ticks"],2)
        self.assertEqual(result["predicted_grip"][-1],-1.)

    def test_detects_conflicting_labels_for_identical_encoded_frames(self):
        f=dict(state=np.zeros((2,8)),slot_in_arm=np.tile(np.eye(4),(2,1,1)),head_mask=np.ones((2,3,3)))
        for side in ("head","wrist"):
            f[f"{side}_depth_fused_mm"]=np.full((2,3,3),500)
            for name in ("raw","fused"):
                f[f"{side}_valid_{name}"]=np.ones((2,3,3))
        y=np.zeros((2,8))
        y[:,7]=[.7,-1.]
        result=input_contrast(f,y,0,1)
        self.assertTrue(result["exact_same_encoded_observation"])
        self.assertEqual(result["expected_gripper"],[.7,-1.])
        f["wrist_depth_fused_mm"][1,1,1]=501
        result=input_contrast(f,y,0,1)
        self.assertFalse(result["exact_same_encoded_observation"])
        self.assertGreater(result["cameras"]["wrist"]["changed_fraction"],0.)

    def test_plateau_excludes_missing_target_and_does_not_use_post_close_frames(self):
        points=[[.002,0,0,1],[.0005,0,0,1],[0,0,0,0],[.0002,0,0,1],[0,0,0,1],[4.,0,0,1]]
        result=target_pose_plateau(points,4)
        self.assertEqual(result["consecutive_open_approach_steps_within_one_mm"],1)
        self.assertEqual(len(result["previous_steps"]),4)
        self.assertIsNone(result["previous_steps"][2]["distance_to_observed_closure_target_mm"])
        self.assertFalse(target_pose_plateau(points,2)["closure_target_visible"])
