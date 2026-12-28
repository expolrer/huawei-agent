#!/usr/bin/env python3
"""Serve a single-arm DexGraspVLA checkpoint to RoboTwin's policy evaluator."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ROOT / "third_party" / "RoboTwin"
XPOLICYLAB_ROOT = ROBOTWIN_ROOT / "XPolicyLab"
for path in (ROOT, ROBOTWIN_ROOT, XPOLICYLAB_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from client_server.tcp.model_server import ModelServer  # noqa: E402
from controller.workspace.train_dexgraspvla_controller_workspace import (  # noqa: E402
    TrainDexGraspVLAControllerWorkspace,
)


class Model:
    def __init__(self, checkpoint: Path, side: str, device: str, chunk_size: int):
        if side not in {"left", "right"}:
            raise ValueError(f"Unsupported side: {side}")
        if not 1 <= chunk_size <= 32:
            raise ValueError("chunk_size must be between 1 and 32")
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

        workspace = TrainDexGraspVLAControllerWorkspace.create_from_checkpoint(
            checkpoint, exclude_keys=("optimizer", "lr_scheduler")
        )
        if workspace.cfg.task.side != side:
            raise ValueError(
                f"Checkpoint side {workspace.cfg.task.side} does not match {side}"
            )
        self.policy = workspace.model.to(device).eval()
        self.side = side
        self.device = torch.device(device)
        self.chunk_size = chunk_size
        self.observation = None
        self.deterministic_actions = False
        self._action_query_index = 0

    def reset(self):
        self.observation = None
        self._action_query_index = 0

    def update_obs(self, obs):
        self.observation = obs

    @staticmethod
    def _image_tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected HWC RGB image, got {image.shape}")
        tensor = torch.from_numpy(image.copy()).to(device).float()
        if image.dtype == np.uint8:
            tensor = tensor / 255.0
        elif float(tensor.max()) > 1.0:
            tensor = tensor / 255.0
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        return F.interpolate(
            tensor, size=(518, 518), mode="bilinear", align_corners=False
        ).unsqueeze(1)

    def _model_obs(self):
        if self.observation is None:
            raise RuntimeError("update_obs must be called before get_action")
        vision = self.observation["vision"]
        head = self._image_tensor(vision["cam_head"]["color"], self.device)
        wrist = self._image_tensor(
            vision[f"cam_{self.side}_wrist"]["color"], self.device
        )
        full_mask = torch.ones_like(head[:, :, :1])
        state = self.observation["state"]
        arm = np.asarray(state[f"{self.side}_arm_joint_state"], dtype=np.float32)
        gripper = np.asarray(
            state[f"{self.side}_ee_joint_state"], dtype=np.float32
        )
        joints = np.concatenate([arm.reshape(-1), gripper.reshape(-1)])
        if joints.shape != (8,):
            raise ValueError(f"Expected 8D {self.side} state, got {joints.shape}")
        return {
            "head_rgbm": torch.cat([head, full_mask], dim=2),
            "wrist_rgb": wrist,
            "robot_state": torch.from_numpy(joints)
            .to(self.device)
            .reshape(1, 1, 8),
        }

    def get_action(self):
        obs = self._model_obs()
        seeded = bool(getattr(self, "deterministic_actions", False))
        query_index = getattr(self, "_action_query_index", 0)
        episode_seed = self.observation.get("additional_info", {}).get("episode_seed")
        if seeded and episode_seed is None:
            raise ValueError("Deterministic sampling requires an episode_seed")
        devices = list(range(torch.cuda.device_count())) if seeded and self.device.type == "cuda" else []
        rng_context = torch.random.fork_rng(devices=devices) if seeded else nullcontext()
        with rng_context:
            if seeded:
                torch.manual_seed((int(episode_seed) * 1_000_003 + query_index) % (2**63 - 1))
            with torch.inference_mode(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
                enabled=self.device.type == "cuda",
            ):
                actions = self.policy.predict_action(obs)
        self._action_query_index = query_index + 1
        actions = actions[0, : self.chunk_size].float().cpu().numpy()
        if not np.isfinite(actions).all():
            raise ValueError("Policy predicted a non-finite action")
        return [
            {
                f"{self.side}_arm_joint_state": row[:7],
                f"{self.side}_ee_joint_state": row[7:8],
            }
            for row in actions
        ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, default=4)
    args = parser.parse_args()
    model = Model(
        args.checkpoint.resolve(),
        args.side,
        f"cuda:{args.gpu}",
        args.chunk_size,
    )
    print(
        f"Loaded {args.side} checkpoint {args.checkpoint} on cuda:{args.gpu}",
        flush=True,
    )
    ModelServer(model, host="127.0.0.1", port=args.port).start()


if __name__ == "__main__":
    main()
