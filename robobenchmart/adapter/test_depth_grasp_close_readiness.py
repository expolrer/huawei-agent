import unittest

import numpy as np

from audit_depth_grasp_close_readiness import causal_motion_context, features, first_ready, observed_pose_delta


class CloseReadinessTest(unittest.TestCase):
    def test_pose_delta_separates_stock_movement_and_hand_motion(self):
        base = dict(measured_tcp_xyz=[0.,0.,0.], measured_tcp_quat=[1.,0.,0.,0.],
                    target_xyz=[.10,0.,0.], measured_arm=[0.]*7)
        shifted = dict(base, measured_tcp_xyz=[.0002,0.,0.])
        d = observed_pose_delta(shifted,base)
        self.assertAlmostEqual(d["tcp_displacement_m"],.0002)
        self.assertEqual(d["target_displacement_m"],0.)

    def test_pick_history_does_not_look_at_future_tool_positions(self):
        prefix = np.array([[0.,0.,0.],[.01,0.,0.],[.01,0.,0.]])
        a = causal_motion_context(prefix)
        b = causal_motion_context(np.vstack([prefix,[.2,0.,0.],[.2,0.,0.]]))
        np.testing.assert_array_equal(a,b[:len(prefix)])
        self.assertEqual(a[-1,2],1./20)
        self.assertEqual(b[len(prefix),2],0.)

    def test_invalid_or_moving_sample_breaks_readiness_dwell(self):
        scores = np.array([.99, .99, .99, np.nan, .91, .99, .99, .99])
        speed = np.array([0.,0.,.05,0.,0.,0.,0.,0.])
        self.assertEqual(first_ready(scores,speed,.95,3),7)
        self.assertIsNone(first_ready(scores,speed,.95,4))

    def test_tcp_relative_measurement_is_invariant_to_world_translation(self):
        x = np.array([.12,.04,.5])
        span = np.array([.06,.04,.2])
        q = np.array([1.,0.,0.,0.])
        a = features(x,span,np.eye(3),np.zeros(3),np.array([.1,.1,.2]),q,.01)
        b = features(x,span,np.eye(3),np.array([1.,2.,3.]),np.array([1.1,2.1,3.2]),q,.01)
        np.testing.assert_allclose(a,b,atol=1e-12)
