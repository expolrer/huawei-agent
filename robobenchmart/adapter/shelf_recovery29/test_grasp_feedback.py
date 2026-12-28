import unittest
from unittest.mock import Mock, patch

import numpy as np

from grasp_feedback import (assess_grasp, confirm_reobserved_follow, handle_feedback, jaw_readback,
                            load_window, temporal_motion_feedback)


def load(pairs):
    return load_window(dict(dt_s=.01,samples=[
        dict(t_s=(i+1)*.01,left_n=left,right_n=right) for i,(left,right) in enumerate(pairs)]))


def track(a,b,*_):
    shift=.002*(b-a)
    return dict(tracking=dict(status="pair_matched",residual_p90_m=.0005,
                             view_support={"wrist":dict(matched=12)},
                             center_slot_m=[0.,0.,.002*b],signed_axis_slot=[0.,0.,1.]),
                expected_gripped_delta_m=[0.,0.,shift],object_delta_m=[0.,0.,shift])


class FeedbackTest(unittest.TestCase):
    def test_force_must_be_simultaneous(self):
        self.assertEqual(load([(1.,1.1)]*15)["status"],"bilateral_sustained")
        self.assertEqual(load([(1.,.01)]*15)["status"],"one_sided")
        self.assertEqual(load([(1.,0.),(0.,1.)]*8)["status"],"no_sustained_pair")
        self.assertEqual(load([(1.,1.)]*4)["status"],"load_unavailable")

    def test_single_camera_can_confirm_with_temporal_evidence(self):
        force=load([(1.,1.)]*15)
        self.assertEqual(assess_grasp(force,track(0,3))["status"],"rgbd_occluded_or_ambiguous")
        with patch("grasp_feedback.motion_feedback",side_effect=track):
            result=temporal_motion_feedback([(.05*i,i) for i in range(4)],np.eye(4),None,{},None)
        jaws = jaw_readback([.018, .019], [0., 0.])
        self.assertEqual(assess_grasp(force,result,jaws=jaws)["status"],"grasp_follow_confirmed")
        self.assertEqual(assess_grasp(force,result)["action"],"observe_again")

    def test_motion_below_resolution_is_not_a_miss(self):
        result=track(0,1)
        result.update(temporal_cross_check=dict(status="same_view_temporal_verified"),object_delta_m=[0.,0.,0.])
        self.assertEqual(assess_grasp(load([(1.,.02)]*15),result)["action"],"observe_again")
        result["expected_gripped_delta_m"]=[0.,0.,.006]
        empty = jaw_readback([.0001, .0002], [0., 0.])
        self.assertEqual(assess_grasp(load([(0.,0.)]*15),result,jaws=empty)["action"],
                         "plan_checked_open_retreat_reacquire")
        for pairs in ((1.,.02), (1.,1.)):
            self.assertEqual(assess_grasp(load([pairs]*15),result,jaws=empty)["action"],"observe_again")
        self.assertEqual(assess_grasp(load([(0.,0.)]*15),result)["action"],"observe_again")

    def test_asymmetric_or_invalid_jaw_position_is_not_confirmed(self):
        self.assertEqual(jaw_readback([.001, .012], [0.,0.])["status"],"jaw_readback_ambiguous")
        self.assertEqual(jaw_readback([np.nan, .012], [0.,0.])["status"],"jaw_readback_unavailable")

    def test_pause_does_not_execute_retry(self):
        observe=Mock(return_value=dict(status="captured_stationary_frames"))
        retry=Mock(return_value=dict(retry_executed=True))
        paused=handle_feedback(dict(action="observe_again"),observe_stationary=observe,retry_checked=retry)
        self.assertFalse(paused["retry_executed"])
        observe.assert_called_once()
        retry.assert_not_called()
        self.assertTrue(handle_feedback(dict(action="plan_checked_open_retreat_reacquire"),
                                        observe_stationary=observe,retry_checked=retry)["retry_executed"])

    def test_depth_follow_requires_valid_static_recapture_and_stable_wrist(self):
        decision=dict(status="rgbd_occluded_or_ambiguous",action="observe_again")
        force=load([(1.,1.)]*15)
        recapture=dict(status="captured_stationary_frames")
        view=dict(camera="wrist",status="follow_preferred",pixels=27,heldout_gain_over_static_m=.001)
        fit=dict(expected_delta_m=[.006,0.,0.],views=[view])
        jaws = jaw_readback([.018, .019], [0., 0.])
        self.assertEqual(confirm_reobserved_follow(decision,force,recapture,[fit]*3,jaws=jaws)["status"],
                         "grasp_follow_confirmed_by_reobserved_depth")
        moved=dict(fit,expected_delta_m=[.008,0.,0.])
        self.assertEqual(confirm_reobserved_follow(decision,force,recapture,[fit,fit,moved],jaws=jaws)["status"],
                         "grasp_depth_follow_hand_not_settled")
        self.assertEqual(confirm_reobserved_follow(decision,force,dict(status="observation_guarded_stop"),[fit]*3),
                         decision)


if __name__=="__main__":
    unittest.main()
