"""Check a previously successful controller using the current evaluation adapter."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from eval_fixed_arm import ModelClient, RBM_ROOT, evaluate_seed


def main():
    root = Path(__file__).resolve().parent
    output = root / "audits/evaluation_contract_20261020/baseline_model"
    output.mkdir(exist_ok=True)
    manifest = json.loads((root / "data/fanta_100/split_manifest.json").read_text())
    os.chdir(RBM_ROOT)
    results = []
    with ModelClient(host="127.0.0.1", port=19082, timeout=120) as client:
        for entry in manifest["validation"]["episodes"][:3]:
            path = Path(entry["npz"])
            with np.load(path, allow_pickle=False) as episode:
                env_id = str(episode["env_id"]) if "env_id" in episode else "PickToBasketContFantaEnv"
                scene = Path(str(episode["scene_dir"])) if "scene_dir" in episode else RBM_ROOT / "demo_envs/pick_to_basket"
                commands = episode["setup_actions"].copy()
            setup_path = output / f"preparation_{entry['seed']}.npz"
            np.savez(setup_path, seed=entry["seed"], env_id=env_id, scene_dir=str(scene), setup_actions=commands)
            args = SimpleNamespace(env_id=env_id, scene_dir=scene, mask_mode="oracle",
                                   standoff=entry["attempt"]["standoff"],
                                   torso_extra=entry["attempt"].get("torso_extra", 0),
                                   save_video=True, output=output, horizon=500, max_body_drift=0.03)
            result = evaluate_seed(entry["seed"], args, client, setup_episode=setup_path)
            result["kind"] = "known_fanta_model_oracle_positive_control"
            results.append(result)
            (output.parent / "baseline_model.json").write_text(json.dumps(results, indent=2) + "\n")
            print(json.dumps(result), flush=True)
            if result["success"]:
                print("KNOWN_MODEL_CLOSED_LOOP_POSITIVE_CONTROL_PASSED", flush=True)
                return
    raise SystemExit("Known-model positive control did not succeed in the three diagnostic seeds")


if __name__ == "__main__":
    main()
