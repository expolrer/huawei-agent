import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.home() / "robot/dexgraspvla/scripts"))
from dexgraspvla_robotwin_policy import Model


class RandomPolicy:
    def predict_action(self, obs):
        return torch.randn(1, 4, 8)


def fixture(seed):
    model = object.__new__(Model)
    model.device, model.chunk_size = torch.device("cpu"), 4
    model.side = "left"
    model.policy = RandomPolicy()
    model._model_obs = lambda: {}
    model.deterministic_actions = True
    model.reset()
    model.update_obs({"additional_info": {"episode_seed": seed}})
    return model


def actions(model):
    return np.stack([np.concatenate([r["left_arm_joint_state"], r["left_ee_joint_state"]])
                     for r in model.get_action()])


class SamplingTests(unittest.TestCase):
    def test_paired_queries_ignore_unrelated_random_calls(self):
        first, second = fixture(230000), fixture(230000)
        before = torch.random.get_rng_state().clone()
        a = actions(first)
        torch.testing.assert_close(before, torch.random.get_rng_state(), rtol=0, atol=0)
        torch.randn(1000)
        np.testing.assert_array_equal(a, actions(second))
        b = actions(first)
        torch.randn(37)
        np.testing.assert_array_equal(b, actions(second))
        self.assertFalse(np.array_equal(a, b))
        first.reset()
        first.update_obs({"additional_info": {"episode_seed": 230000}})
        np.testing.assert_array_equal(a, actions(first))
        self.assertFalse(np.array_equal(a, actions(fixture(230004))))

    def test_requires_episode_seed_when_enabled(self):
        model = fixture(1)
        model.observation = {}
        with self.assertRaisesRegex(ValueError, "episode_seed"):
            actions(model)

    def test_default_sampling_still_consumes_global_rng(self):
        model = fixture(1)
        model.deterministic_actions = False
        before = torch.random.get_rng_state().clone()
        actions(model)
        self.assertFalse(torch.equal(before, torch.random.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
