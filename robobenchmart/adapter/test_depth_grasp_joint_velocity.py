import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from depth_grasp_joint_velocity import episode_features, frame_features, step_feature
from evaluate_depth_grasp_dit import rollout_prepared
from queue_depth_grasp_joint_velocity import FIT_KEYS, same_fit
from train_depth_grasp_dit import normalized_state, train_only_stats
from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy


class JointVelocityTest(unittest.TestCase):
    def test_causal_episode_features_match_live_step_exactly(self):
        states = np.arange(40, dtype=np.float32).reshape(5, 8) ** 2 / 2500.
        data = {"state": states, "stamp_s": np.arange(len(states)) / 20.}
        actual = episode_features(data)
        expected = [step_feature(q[:7], None if i == 0 else states[i-1, :7])
                    for i, q in enumerate(states)]
        np.testing.assert_array_equal(actual, expected)
        states[-1, :7] += .5
        np.testing.assert_array_equal(episode_features(data)[:-1], actual[:-1])
        with self.assertRaisesRegex(ValueError, "contiguous"):
            episode_features(dict(data, stamp_s=[0., .05, .1, .2, .25]))

    def test_missing_is_distinct_from_stationary_and_normalization_ignores_missing(self):
        state = np.zeros((3, 8), dtype=np.float32)
        data = {"state": state, "action": state, "slot_in_arm": np.stack([np.eye(4)] * 3)}
        v = np.stack([step_feature(state[0, :7]), step_feature(state[1, :7], state[0, :7]),
                      step_feature(np.full(7, .1), state[1, :7])])
        with patch("train_depth_grasp_dit.np.load") as loader:
            loader.return_value.__enter__.return_value = data
            stats = train_only_stats(Path("."), [{"file": "mock.npz"}], target_features={"mock.npz": v})
        np.testing.assert_array_equal(stats["state_mean"][17:24], np.ones(7))
        np.testing.assert_array_equal(normalized_state(data, 0, stats, v[0])[17:], np.zeros(8))
        self.assertEqual(normalized_state(data, 1, stats, v[1])[-1], 1.)
        with self.assertRaisesRegex(ValueError, "availability"):
            frame_features({"joint_velocity": np.array([[1.] * 7 + [0.]])})

    def test_rollout_uses_preceding_measured_step_not_previous_replan_or_command(self):
        controls = dict(control_hz=20, chunk=6, max_steps=7, require_consecutive_holds=6,
                        clearance_m=.017)
        joint = SimpleNamespace(name="joint")
        body = SimpleNamespace(get_active_joints=lambda: [joint], qlimits=np.array([[[-1., 1.]]]))
        received = []
        states = np.zeros((8, 8), dtype=np.float32)
        states[:, :7] = np.arange(8)[:, None] ** 2 / 1000.

        class Capture:
            def __init__(self, *args, **kwargs):
                self.events = []
                self.body = np.empty(0)
                self.contacts = []
                self.joint_names = ["joint"] * 7
                self.max_base_drift = self.max_lift_drift = 0.
                self.unwrapped = SimpleNamespace(control_freq=20, agent=SimpleNamespace(robot=body), cap=self)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def register_rear(self, job):
                pass

            def read(self, command):
                return {"state": states[len(self.events)], "head_mask": np.array([True])}

            def tick(self, *args):
                self.events.append(dict(held=False))

        def predict(frame, rng):
            received.append(frame_features(frame).copy())
            return np.zeros((16, 8), dtype=np.float32)

        sim = SimpleNamespace(Capture=Capture, Rejected=ValueError, collect=SimpleNamespace(
            as_numpy=np.asarray, arm_state=lambda b, n: states[len(b.cap.events)]))
        policy = SimpleNamespace(device=torch.device("cpu"), joint_velocity=True, predict=predict)
        job = dict(id=1, actor="a", sku="a", level=2, column=1, row=1, rollout_seed=123)
        for _ in range(2):
            result = rollout_prepared(sim, None, policy, (None, None, None, None, None, {}, job), controls)
            self.assertIsNone(result["error"])
        expected = [step_feature(states[0, :7]), step_feature(states[6, :7], states[5, :7])] * 2
        np.testing.assert_array_equal(received, expected)

    def test_checkpoint_protocol_cannot_default_to_old_input(self):
        with patch("train_depth_grasp_rebuilt_dit.torch.load", return_value={
            "protocol": "rebuilt_sequence_v_prediction_prefix_supervision_v1",
            "rebuilt_manifest_sha256": "base", "fully_trained": True,
            "aligned_training_view_sha256": "opening", "corrective_training_view_sha256": "corrective",
            "joint_velocity_protocol": "measured_arm_previous_control_step_v1",
        }):
            with self.assertRaisesRegex(ValueError, "exact rebuilt scene"):
                RebuiltDiTPolicy("unused", "cpu", "base", "opening", "corrective")

    def test_comparison_rejects_changed_training_view_or_budget(self):
        base = {field: field for field in FIT_KEYS}
        candidate = dict(base, state_width=25, joint_velocity_protocol="velocity")
        result = dict(epochs=16, optimizer_updates=8000, promoted=False)
        same_fit(base, candidate, result, result, "velocity")
        with self.assertRaisesRegex(ValueError, "sole fit change"):
            same_fit(base, dict(candidate, corrective_training_view_sha256="different"), result, result, "velocity")
        with self.assertRaisesRegex(ValueError, "sole fit change"):
            same_fit(base, candidate, result, dict(result, optimizer_updates=7999), "velocity")
