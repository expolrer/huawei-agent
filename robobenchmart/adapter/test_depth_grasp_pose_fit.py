import unittest
from unittest.mock import patch

import numpy as np
import torch

from audit_depth_grasp_pose_fit import check_stats, optimizer_steps


class PoseFitTest(unittest.TestCase):
    def test_saved_normalizer_must_match_recomputed_values(self):
        raw=dict(state_mean=np.zeros(17,dtype=np.float32),state_std=np.ones(17,dtype=np.float32))
        normalizer={k:torch.from_numpy(v.copy()) for k,v in raw.items()}
        normalizer.update(action_mean=torch.zeros(8),action_std=torch.ones(8))
        with (patch("audit_depth_grasp_pose_fit.train_only_stats",side_effect=lambda *_:dict(raw)),
              patch("audit_depth_grasp_pose_fit.relative_action_scale",return_value=np.ones(8,dtype=np.float32))):
            check_stats(None,[],normalizer)
            normalizer["state_mean"][0]=.125
            with self.assertRaisesRegex(ValueError,"normalization differs"):
                check_stats(None,[],normalizer)

    def test_persisted_optimizer_steps_are_not_inferred_from_epoch_text(self):
        model=torch.nn.Linear(2,1)
        optim=torch.optim.AdamW(model.parameters())
        for _ in range(2):
            optim.zero_grad()
            model(torch.ones(1,2)).square().sum().backward()
            optim.step()
        state=optim.state_dict()
        self.assertEqual(optimizer_steps(state,2),2)
        with self.assertRaisesRegex(ValueError,"completed batch count"):
            optimizer_steps(state,3)
        state["state"].pop(next(iter(state["state"])))
        with self.assertRaisesRegex(ValueError,"all trained parameters"):
            optimizer_steps(state,2)
