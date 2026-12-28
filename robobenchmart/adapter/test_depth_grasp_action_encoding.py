import unittest

import numpy as np

from depth_grasp_action_encoding import relative_action_scale, relative_targets
from depth_grasp_contract import ACTION_HORIZON, action_window


class RelativeActionEncodingTest(unittest.TestCase):
    def test_hold_is_zero_at_any_observed_joint_posture(self):
        state = np.array([3., -2.3, 1.2, 0., -.9, 1.1, -1.8, .045], dtype=np.float32)
        action = state.copy()
        action[-1] = .76
        targets = relative_targets(np.repeat(action[None], ACTION_HORIZON, axis=0), state)
        np.testing.assert_array_equal(targets[:, :7], 0.)
        np.testing.assert_array_equal(targets[:, -1], action[-1])

    def test_every_real_future_target_and_gripper_endpoint_fits_the_bound(self):
        rng = np.random.default_rng(12)
        state = rng.normal(size=(30, 8)).astype(np.float32)
        action = rng.normal(size=(30, 8)).astype(np.float32)
        action[:, -1] = .5
        scale = relative_action_scale([(state, action)], 3.)
        for i in range(len(state)):
            window, mask = action_window(action, i)
            relative = relative_targets(window[mask], state[i])
            self.assertLessEqual(np.abs(relative / scale).max(), 3.)
            relative[:, :7] += state[i, :7]
            np.testing.assert_allclose(relative, window[mask], atol=5e-7)
        self.assertGreaterEqual(float(scale[-1]) * 3., 1.)
        with self.assertRaises(ValueError):
            relative_action_scale([], 3.)
