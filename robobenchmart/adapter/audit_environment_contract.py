"""Positive-control replay through the exact closed-loop evaluation adapter."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from eval_fixed_arm import RBM_ROOT, evaluate_seed
from replay_episode import replay


class RecordedActionClient:
    def __init__(self, actions):
        self.actions = actions
        self.index = 0
        self.first_observation = None

    def call(self, name, *args):
        if name == "reset":
            self.index = 0
            self.first_observation = None
        elif name == "update_obs":
            if self.first_observation is None:
                self.first_observation = args[0]
            return None
        elif name == "get_action":
            rows = self.actions[self.index:self.index + 4]
            if not len(rows):
                rows = self.actions[-1:]
            self.index += len(rows)
            return [{"left_arm_joint_state": row[:7].copy(),
                     "left_ee_joint_state": row[7:8].copy()} for row in rows]
        else:
            raise ValueError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(RBM_ROOT)
    results = []
    for item, folder in (("nestle", "nestle_75"), ("stars", "stars_75"), ("fanta", "fanta_100")):
        manifest = json.loads((root / "data" / folder / "split_manifest.json").read_text())
        entry = manifest["validation"]["episodes"][0]
        path = Path(entry["npz"])
        with np.load(path, allow_pickle=False) as episode:
            actions = episode["action"].copy()
            full = episode["full_actions"].copy()
            legacy = "env_id" not in episode or "scene_dir" not in episode
            env_id = str(episode["env_id"]) if "env_id" in episode else "PickToBasketContFantaEnv"
            scene = Path(str(episode["scene_dir"])) if "scene_dir" in episode else RBM_ROOT / "demo_envs/pick_to_basket"
            setup_commands = episode["setup_actions"].copy()
        np.testing.assert_array_equal(actions, full[:, :8])
        run = output / f"expert8_{item}"
        run.mkdir(exist_ok=True)
        setup_path = path
        if legacy:
            if item != "fanta":
                raise ValueError("Only legacy Fanta episodes may omit environment provenance")
            setup_path = run / "legacy_preparation.npz"
            np.savez(setup_path, seed=entry["seed"], env_id=env_id, scene_dir=str(scene),
                     setup_actions=setup_commands)
        eval_args = SimpleNamespace(env_id=env_id, scene_dir=scene, mask_mode="oracle",
                                    standoff=entry["attempt"]["standoff"],
                                    torso_extra=entry["attempt"].get("torso_extra", 0.0),
                                    save_video=True, output=run, horizon=500, max_body_drift=0.03)
        client = RecordedActionClient(actions)
        adapted = evaluate_seed(entry["seed"], eval_args, client, setup_episode=setup_path)
        with np.load(path, allow_pickle=False) as episode:
            expected_head = episode["head_rgbm"][0, ..., :3]
            expected_wrist = episode["wrist_rgb"][0]
            expected_state = episode["robot_state"][0]
        first = client.first_observation
        actual_state = np.concatenate([first["state"]["left_arm_joint_state"], first["state"]["left_ee_joint_state"]])
        inputs = {
            "head_rgb_mean_abs_error": float(np.abs(first["vision"]["cam_head"]["color"].astype(np.int16) - expected_head.astype(np.int16)).mean()),
            "wrist_rgb_mean_abs_error": float(np.abs(first["vision"]["cam_left_wrist"]["color"].astype(np.int16) - expected_wrist.astype(np.int16)).mean()),
            "state_max_abs_error": float(np.max(np.abs(actual_state - expected_state))),
        }
        reference = replay(path, scene, env_id)
        report = {"item": item, "source": str(path), "kind": "expert_positive_control_not_model",
                  "adapter": adapted, "reference": reference, "initial_inputs": inputs}
        results.append(report)
        (output / "environment.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(report), flush=True)
    passed = all(row["adapter"]["success"] and row["reference"]["verified"] for row in results)
    print("ENVIRONMENT_AUDIT_PASSED" if passed else "ENVIRONMENT_AUDIT_FAILED", flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
