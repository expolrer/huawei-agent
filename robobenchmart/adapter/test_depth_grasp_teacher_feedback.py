import unittest

import numpy as np

from audit_depth_grasp_teacher_feedback import approach_windows, phase_windows, rate_limited, scored_window


class TeacherFeedbackAuditTest(unittest.TestCase):
    def test_teacher_single_query_respects_command_rate_limit(self):
        actual=rate_limited(np.array([[1.,-1.],[1.,-1.],[1.,-1.]]),[.1,-.1])
        np.testing.assert_allclose(actual,[[.145,-.145],[.19,-.19],[.235,-.235]])

    def test_transition_anchors_prefer_recorded_phase_to_a_fixed_wall_time(self):
        got=phase_windows(np.repeat(np.arange(4),[48,14,20,10]))
        self.assertEqual(got,dict(before_close=42,first_close=48,first_exit=62,continued_exit=68))
        with self.assertRaises(ValueError):
            phase_windows(np.repeat(np.arange(4),[5,14,20,10]))

    def test_approach_windows_do_not_silently_cross_into_closed_gripper(self):
        self.assertEqual(approach_windows(np.repeat(np.arange(4),[48,14,20,10])),
                         dict(first_6=0,after_first_12=12,approach_42=42,before_close=42,
                              first_close=48,first_exit=62,continued_exit=68))
        with self.assertRaisesRegex(ValueError,"overlap expert closure"):
            approach_windows(np.repeat(np.arange(4),[47,14,20,10]))

    def test_open_when_expert_closes_counts_only_the_executed_prefix(self):
        ref=np.zeros((6,8))
        ref[:,7]=-1.
        predicted=np.zeros((32,8))
        predicted[:6,7]=[-1.,.5,-.9,1.,-1.,-1.]
        predicted[6:,7]=1.
        metrics=scored_window(predicted,ref,np.zeros(7),np.tile([-1.,1.],(7,1)))
        self.assertEqual(metrics["predicted_open_on_close"],2)
        self.assertEqual(metrics["full_close_reference_ticks"],6)
        self.assertEqual(metrics["strong_close_predicted_ticks"],4)
        self.assertEqual(metrics["strong_close_reference_ticks"],6)
        self.assertAlmostEqual(metrics["gripper_command_mae"],.6)
