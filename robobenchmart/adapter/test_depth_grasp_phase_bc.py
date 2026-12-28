import unittest

import numpy as np
import torch

from depth_grasp_trajectory_bc import ACC, HZ, KNOTS, VEL, bounded_trajectory, predict_vectors, train_vectors

from train_depth_grasp_phase_bc import (
    CHUNK, CLOSE_CHUNKS, PhaseClock, PhaseModel, target_window,
)


class PhaseBcTests(unittest.TestCase):
    def test_trigger_is_monotonic_and_reset_per_rollout(self):
        clock = PhaseClock()
        self.assertEqual(clock.observe(.49), 0)
        clock.issued()
        self.assertEqual(clock.observe(.5), 1)
        for _ in range(CLOSE_CHUNKS):
            self.assertEqual(clock.observe(0.), 1)
            clock.issued()
        self.assertEqual(clock.observe(0.), 2)
        self.assertEqual(clock.observe(1.), 2)
        clock.reset()
        self.assertEqual(clock.observe(0.), 0)

    def test_targets_use_measured_state_and_mask_padding(self):
        phase = np.array([0, 0, 1, 1, 2, 3], dtype=np.uint8)
        action = np.full((len(phase), 8), .29, dtype=np.float32)
        state = np.full_like(action, .25)
        arm, valid, mode, trigger, grip = target_window(action, state, phase, 0)
        self.assertEqual((mode, bool(trigger), int(valid.sum())), (0, True, CHUNK))
        np.testing.assert_allclose(arm, .04, atol=1e-7)
        self.assertAlmostEqual(float(grip), .29)
        _, valid, mode, _, _ = target_window(action, state, phase, len(phase) - 1)
        self.assertEqual((mode, int(valid.sum())), (2, 1))

    def test_forward_and_backward(self):
        model = PhaseModel()
        delta, logit, aperture = model(torch.zeros(3, 4, 96, 96), torch.zeros(3, 3, 96, 96),
                                       torch.zeros(3, 17), torch.arange(3))
        self.assertEqual(tuple(delta.shape), (3, CHUNK, 7))
        self.assertTrue(torch.isfinite(aperture).all())
        (delta.square().mean() + logit.square().mean() + aperture.square().mean()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_complete_plan_obeys_motion_limits_and_does_not_reopen(self):
        k = np.zeros((3, KNOTS, 8))
        k[0, :, 7] = .7
        k[0, :, 0] = .3 * np.linspace(0, 1, KNOTS) ** 2
        k[1, :, 0] = .3
        k[2, :, 0] = .3 * (1 - np.linspace(0, 1, KNOTS) ** 2)
        actions = bounded_trajectory(k, [130, 14, 50], np.zeros(7))
        v = np.diff(np.vstack((np.zeros(7), actions[:, :7])), axis=0) * HZ
        a = np.diff(np.vstack((np.zeros(7), v, np.zeros(7))), axis=0) * HZ
        self.assertLessEqual(np.abs(v).max(), VEL + 1e-5)
        self.assertLessEqual(np.abs(a).max(), ACC + 1e-4)
        self.assertTrue(np.all(actions[np.flatnonzero(actions[:, 7] < 0)[0]:, 7] == -1))

    def test_kernel_residual_uses_train_mean_outside_coverage(self):
        model = train_vectors(np.vstack((np.zeros(10), np.ones(10))), np.array([[0.], [2.]]))
        np.testing.assert_allclose(predict_vectors(model, np.ones((1, 10)) * 30), [[1.]])


if __name__ == "__main__":
    unittest.main()
