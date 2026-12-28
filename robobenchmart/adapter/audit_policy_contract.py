"""Compare production policy preprocessing and checkpoint state to training."""

import argparse
import json
import sys
from pathlib import Path

import dill
import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parent
DEX = Path.home() / "robot/dexgraspvla"
sys.path.insert(0, str(DEX))
sys.path.insert(0, str(DEX / "scripts"))

from controller.dataset.single_arm_mask_image_dataset import SingleArmMaskImageDataset
from controller.model.common.normalizer import LinearNormalizer
from dexgraspvla_full_robotwin_policy import Model as FullModel
from dexgraspvla_robotwin_policy import Model as ControllerModel


def frame_observation(path):
    with np.load(path, allow_pickle=False) as episode:
        head = episode["head_rgbm"][0].copy()
        wrist = episode["wrist_rgb"][0].copy()
        state = episode["robot_state"][0].copy()
        expert_actions = episode["action"][:4].copy()
    observation = {
        "vision": {"cam_head": {"color": head[..., :3]}, "cam_left_wrist": {"color": wrist}},
        "state": {"left_arm_joint_state": state[:7], "left_ee_joint_state": state[7:8]},
    }
    return head, wrist, state, expert_actions, observation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    reports = []
    runs = {"nestle": "fetch_fixed_nestle_finetune25_from_epoch45_v2",
            "stars": "fetch_fixed_stars_finetune25_v2"}
    for item, run in runs.items():
        checkpoint = ROOT / "outputs" / run / "checkpoints/final.ckpt"
        payload = torch.load(checkpoint, map_location="cpu", pickle_module=dill)
        cfg = payload["cfg"]
        model_state = payload["state_dicts"]["model"]
        normalizer = LinearNormalizer()
        normalizer.load_state_dict({key.removeprefix("normalizer."): value
                                    for key, value in model_state.items() if key.startswith("normalizer.")})
        train_data = zarr.open_group(str(ROOT / "data" / f"{item}_75/train_25.zarr"), mode="r")
        recomputed = LinearNormalizer()
        recomputed.fit(data={"action": train_data["data/action"][:],
                             "robot_state": train_data["data/robot_state"][:]}, last_n_dims=1, mode="limits")
        normalizer_error = 0.0
        for key, expected in recomputed.state_dict().items():
            actual = normalizer.state_dict()[key]
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            normalizer_error = max(normalizer_error, float((actual - expected).abs().max()))
        probe_keys = [next(key for key in model_state if key.startswith(prefix))
                      for prefix in ("model.", "obs_encoder.mask_process_net.")]
        probe_tensors = {key: model_state[key].clone() for key in probe_keys}
        image_size = tuple(cfg.task.dataset.image_size)
        del model_state, payload
        policy_model = None
        if args.sample:
            policy_model = ControllerModel(checkpoint, "left", "cpu", 4)
            for key, expected in probe_tensors.items():
                torch.testing.assert_close(policy_model.policy.state_dict()[key], expected, rtol=0, atol=0)
        manifest = json.loads((ROOT / "data" / f"{item}_75/split_manifest.json").read_text())
        frames = []
        for split in ("train", "validation"):
            path = Path(manifest[split]["episodes"][0]["npz"])
            head, wrist, state, expert, observation = frame_observation(path)
            live = object.__new__(FullModel)
            live.device, live.side = torch.device("cpu"), "left"
            live.current_mask, live.observation = head[..., 3], observation
            live.chunk_size = 4
            dataset = object.__new__(SingleArmMaskImageDataset)
            dataset.image_size = image_size
            expected = {
                "head_rgbm": torch.from_numpy(dataset._process_head_batch(head[None])).unsqueeze(0),
                "wrist_rgb": torch.from_numpy(dataset._process_wrist_batch(wrist[None])).unsqueeze(0),
                "robot_state": torch.from_numpy(state).reshape(1, 1, 8),
            }
            actual = live._model_obs()
            errors = {}
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
                errors[key] = float((actual[key] - expected[key]).abs().max())

            class KnownPolicy:
                def predict_action(self, obs):
                    return torch.from_numpy(expert[None])

            live.policy = KnownPolicy()
            packed = ControllerModel.get_action(live)
            unpacked = np.stack([np.concatenate([r["left_arm_joint_state"], r["left_ee_joint_state"]]) for r in packed])
            np.testing.assert_array_equal(unpacked, expert)
            report = {"split": split, "source": str(path), "preprocessing_max_errors": errors,
                      "action_packing_max_error": float(np.max(np.abs(unpacked - expert)))}
            if policy_model is not None:
                live.policy = policy_model.policy
                torch.manual_seed(123)
                rows = ControllerModel.get_action(live)
                predicted = np.stack([np.concatenate([r["left_arm_joint_state"], r["left_ee_joint_state"]]) for r in rows])
                report.update({"oracle_frame_predicted_actions": predicted.tolist(),
                               "expert_actions": expert.tolist(),
                               "oracle_frame_action_mae": float(np.abs(predicted - expert).mean()),
                               "max_first_target_state_difference": float(np.abs(predicted[0] - state).max())})
            frames.append(report)
        reports.append({"item": item, "checkpoint": str(checkpoint),
                        "normalizer_max_error": normalizer_error, "frames": frames})
        args.output.write_text(json.dumps(reports, indent=2) + "\n")
        print(json.dumps({"item": item, "normalizer_max_error": normalizer_error,
                          "frame_checks": frames}), flush=True)
        del policy_model
    print("POLICY_CONTRACT_AUDIT_PASSED", flush=True)


if __name__ == "__main__":
    main()
