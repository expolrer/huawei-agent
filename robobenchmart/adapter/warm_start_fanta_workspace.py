"""Load only model weights for a non-exact continuation of Fetch training."""

from pathlib import Path

import dill
import torch

from controller.workspace.train_dexgraspvla_controller_workspace import (
    TrainDexGraspVLAControllerWorkspace,
)


class WarmStartFantaWorkspace(TrainDexGraspVLAControllerWorkspace):
    def __init__(self, cfg):
        if cfg.policy.start_ckpt_path is not None:
            raise ValueError("Use fanta_init_checkpoint only; workspace restore overwrites the output directory")
        super().__init__(cfg)
        checkpoint = Path(cfg.fanta_init_checkpoint).resolve()
        payload = torch.load(checkpoint, map_location="cpu", pickle_module=dill)
        if "model" not in payload["state_dicts"]:
            raise ValueError(f"No model weights in {checkpoint}")
        self.model.load_state_dict(payload["state_dicts"]["model"], strict=True)
        source_epoch = dill.loads(payload["pickles"]["epoch"])
        source_step = dill.loads(payload["pickles"]["global_step"])
        print(f"Warm-started model from {checkpoint}: epoch={source_epoch}, step={source_step}", flush=True)
