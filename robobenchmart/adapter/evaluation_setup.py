"""Read only recorded preparation commands for matched evaluation starts."""

from pathlib import Path

import numpy as np


def load_preparation_commands(path, seed, env_id, scene_dir):
    with np.load(path, allow_pickle=False) as episode:
        if int(episode["seed"]) != seed or str(episode["env_id"]) != env_id:
            raise ValueError(f"Preparation episode identity mismatch: {path}")
        if Path(str(episode["scene_dir"])).resolve() != Path(scene_dir).resolve():
            raise ValueError(f"Preparation scene mismatch: {path}")
        commands = np.asarray(episode["setup_actions"], dtype=np.float32).copy()
    if commands.ndim != 2 or commands.shape[1] != 13 or not len(commands):
        raise ValueError(f"Preparation commands must be nonempty Fetch actions (T, 13): {path}")
    if not np.isfinite(commands).all():
        raise ValueError(f"Non-finite preparation commands: {path}")
    return commands


def load_preparation_target_actor(path):
    with np.load(path,allow_pickle=False) as episode:
        if "target_actor" not in episode:
            return None
        identity=episode["target_actor"]
        if identity.shape!=() or identity.dtype.kind not in ("U","S"):
            raise ValueError("Target actor metadata must be a scalar string")
        return str(identity)
