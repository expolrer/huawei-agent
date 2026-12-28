"""Build explicit preparation-only adapters for verified legacy Fanta episodes."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np


def build_manifest(source_manifest, destination, scene):
    original = json.loads(source_manifest.read_text())
    if not original["task"].startswith("PickToBasketContFantaEnv"):
        raise ValueError("Legacy fallback is restricted to the known Fanta collection")
    result = copy.deepcopy(original)
    folder = destination.parent / "fanta_preparation_only"
    folder.mkdir(exist_ok=True, parents=True)
    for split in ("train", "validation"):
        for row in result[split]["episodes"]:
            source = Path(row["npz"])
            attempt = row["attempt"]
            report = json.loads(Path(row["report"]).read_text())
            if report.get("verified") is not True or int(attempt["seed"]) != int(row["seed"]):
                raise ValueError("Missing verified collection provenance")
            with np.load(source, allow_pickle=False) as data:
                if int(data["seed"]) != int(row["seed"]) or int(data["instance_id"]) != int(attempt["instance_id"]):
                    raise ValueError("Legacy episode identity mismatch")
                env_id = str(data["env_id"]) if "env_id" in data else "PickToBasketContFantaEnv"
                recorded_scene = Path(str(data["scene_dir"])).resolve() if "scene_dir" in data else scene.resolve()
                actor = str(data["target_actor"]) if "target_actor" in data else attempt["target_actor"]
                if env_id != "PickToBasketContFantaEnv" or recorded_scene != scene.resolve() or "FantaSaborNaranja2L:" not in actor:
                    raise ValueError("Legacy task, scene or SKU mismatch")
                commands = np.asarray(data["setup_actions"], dtype=np.float32)
                if commands.ndim != 2 or commands.shape[1] != 13 or not len(commands) or not np.isfinite(commands).all():
                    raise ValueError("Invalid preparation commands")
                target = folder / f"{split}_seed_{int(row['seed']):06d}_setup_only.npz"
                np.savez_compressed(target, seed=int(row["seed"]), env_id=env_id, scene_dir=str(recorded_scene),
                                    target_actor=actor, instance_id=int(data["instance_id"]),
                                    setup_actions=commands, robot_state=data["robot_state"][:1],
                                    source_episode=str(source), preparation_only=True)
            row["source_episode_npz"] = str(source)
            row["npz"] = str(target)
    result["preparation_adapter"] = {"purpose": "evaluation setup ONLY, not a training dataset",
                                     "source_manifest": str(source_manifest),
                                     "source_manifest_sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
                                     "expert_task_actions_included": False,
                                     "legacy_environment": "PickToBasketContFantaEnv"}
    destination.write_text(json.dumps(result, indent=2) + "\n")
    return destination
