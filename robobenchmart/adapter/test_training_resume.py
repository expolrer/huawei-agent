import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import dill
import torch
from omegaconf import OmegaConf

from training_resume import restore_training_checkpoint, verify_restored_scheduler


class ResumeTests(unittest.TestCase):
    def test_next_update_matches_uninterrupted_optimizer(self):
        torch.manual_seed(7)
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        factor = lambda step: min(step / 5, 1) * (1 - step / 200)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        x, y = torch.randn(4, 3), torch.randn(4, 2)

        def step(m, opt, sched):
            opt.zero_grad()
            (m(x) - y).square().mean().backward()
            opt.step()
            sched.step()

        for _ in range(50):
            step(model, optimizer, scheduler)
        cfg = OmegaConf.create({"training": {"num_epochs": 10, "use_ema": False}})
        payload = {"cfg": cfg, "state_dicts": {
            "model": copy.deepcopy(model.state_dict()),
            "optimizer": copy.deepcopy(optimizer.state_dict()),
        }, "pickles": {"epoch": dill.dumps(2), "global_step": dill.dumps(49)}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.ckpt"
            torch.save(payload, path, pickle_module=dill)
            resumed = torch.nn.Linear(3, 2)
            resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.001)
            workspace = SimpleNamespace(model=resumed, optimizer=resumed_optimizer, cfg=cfg)
            info = restore_training_checkpoint(workspace, path)
            resumed_scheduler = torch.optim.lr_scheduler.LambdaLR(
                resumed_optimizer, factor, last_epoch=info["optimizer_updates"] - 1)
            verify_restored_scheduler(resumed_scheduler, resumed_optimizer, info)
            self.assertEqual(workspace.epoch, 3)
            self.assertEqual(workspace.global_step, 50)
            step(model, optimizer, scheduler)
            step(resumed, resumed_optimizer, resumed_scheduler)
            for a, b in zip(model.parameters(), resumed.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(scheduler.get_last_lr(), resumed_scheduler.get_last_lr())

            payload["state_dicts"].pop("optimizer")
            torch.save(payload, path, pickle_module=dill)
            with self.assertRaisesRegex(ValueError, "no optimizer"):
                restore_training_checkpoint(workspace, path)


if __name__ == "__main__":
    unittest.main()
