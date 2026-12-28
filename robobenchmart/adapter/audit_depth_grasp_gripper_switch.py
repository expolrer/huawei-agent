"""Check whether a trained DiT starts closing on genuine recorded approach frames."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_target_anchor import digest, load
from train_depth_grasp_dit import depth_input, state_input
from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy


SEEDS = (1729, 1730, 1731, 1732)


def audit(rebuilt, fit, aligned=None):
    torch.set_num_threads(1)
    source = rebuilt / "training_manifest.json"
    examples = load(source)["examples"]
    checkpoint = fit / "latest.pt"
    receipt = load(fit / "finished.json")
    if digest(checkpoint) != receipt["candidate_sha256"]:
        raise ValueError("Unexpected full candidate checkpoint")
    view = None
    if aligned is not None:
        from align_depth_grasp_opening import read_aligned
        examples, view = read_aligned(rebuilt, examples, aligned)
    view_args = (view,) if view is not None else ()
    model = RebuiltDiTPolicy(checkpoint, "cpu", digest(source), *view_args)
    episodes = sorted((r for r in examples if r["job"]["row"] == 1),
                      key=lambda r: (r["job"]["level"], r["job"]["column"]))
    by_stage = defaultdict(list)
    examples_detail = []
    for rec in episodes:
        path = Path(rec["file"])
        if digest(path) != rec["sha256"]:
            raise ValueError("Changed recorded observations")
        with np.load(path, allow_pickle=False) as ep:
            phase = ep["phase"]
            first = int(np.flatnonzero(phase == 1)[0])
            if first <= EXECUTION_CHUNK or first + 2 * EXECUTION_CHUNK > len(phase):
                raise ValueError("Incomplete approach or hand closure observation")
            near = {}
            for side in ("head", "wrist"):
                a, b = (depth_input(ep, t, side) for t in (first-1, first))
                near[side] = float((a == b).float().mean())
            state_delta = float(np.abs(state_input(ep,first) - state_input(ep,first-1)).max())
            keys = [k for k in ep.files if k in {"state", "slot_in_arm", "head_mask"}
                    or k.endswith("_fused_mm") or "_valid_" in k]
            arrays = {k: ep[k] for k in keys}
            labels = ep["action"]
            cases = {}
            for name, t in (("arrival", 0), ("last_open_window", first-EXECUTION_CHUNK),
                            ("first_close_window", first), ("after_demonstrated_close", first+EXECUTION_CHUNK)):
                frame = {k:v[t:t+1] for k,v in arrays.items()}
                expected = labels[t:t+EXECUTION_CHUNK]
                pred = np.stack([model.predict(frame, torch.Generator("cpu").manual_seed(s))[:EXECUTION_CHUNK]
                                 for s in SEEDS])
                reading = dict(arm_mae_rad=float(np.abs(pred[...,:7] - expected[:,:7]).mean()),
                               reference_grip_mean=float(expected[:,7].mean()), predicted_grip_mean=float(pred[...,7].mean()),
                               strong_close_fraction=float((pred[...,7] < -.5).mean()))
                by_stage[name].append(reading)
                cases[name] = reading
            examples_detail.append(dict(sku=rec["job"]["sku"], first_close_frame=first,
                                        previous_frame_camera_equal_fraction=near, input_state_peak_delta=state_delta,
                                        previous_grip=float(labels[first-1,7]), new_grip=float(labels[first,7]),
                                        stages=cases))
    return dict(checkpoint_sha256=receipt["candidate_sha256"], training_observations_only=True,
                sim_commands_executed=0, executed_prefix=EXECUTION_CHUNK, seeds=SEEDS, episodes=len(episodes),
                stages={k:{field:float(np.mean([x[field] for x in v])) for field in v[0]}
                        for k,v in by_stage.items()}, per_episode=examples_detail)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuilt",type=Path,required=True)
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--aligned",type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
