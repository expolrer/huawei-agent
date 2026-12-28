"""Promote 50 verified recordings for the original fixed plan, without rewriting any run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from depth_grasp_contract import save_json


def validate_episode(record, path):
    if (record["control_hz"] != 20 or not record["held_throughout_exit"] or
            record["final_phase"] != "held_clear_of_shelf" or record["exit_clearance_m"] < .017 or
            record["max_base_drift_m"] > .012 or record["max_lift_drift_m"] > .006 or
            not 0. <= record.get("arrival_lift_error_m", float("inf")) <= .002):
        raise ValueError(f"Unsafe or incomplete acceptance record: {path}")
    with np.load(path, allow_pickle=False) as data:
        length = record["frames"]
        if not 6 <= length or any(len(data[k]) != length for k in data.files):
            raise ValueError(f"Frame count mismatch: {path}")
        phase = data["phase"].astype(int)
        if set(phase) != {0, 1, 2, 3} or np.any(np.diff(phase) < 0) or not np.all(phase[-6:] == 3):
            raise ValueError(f"Unexpected grasp/exit phases: {path}")
        if not np.allclose(np.diff(data["stamp_s"]), .05, rtol=0, atol=1e-8):
            raise ValueError(f"Unexpected time base: {path}")
        for field, shape in {"state": (length, 8), "action": (length, 8), "slot_in_arm": (length, 4, 4)}.items():
            x = data[field]
            if x.shape != shape or not np.isfinite(x).all():
                raise ValueError(f"Invalid {field}: {path}")
        for side, size in (("head", 256), ("wrist", 128)):
            raw, fused, valid, valid_fused, mask = [data[side+"_"+k] for k in
                ("depth_raw_mm", "depth_fused_mm", "valid_raw", "valid_fused", "mask")]
            for arr, dtype in ((raw, np.uint16), (fused, np.uint16), (valid, np.uint8),
                               (valid_fused, np.uint8), (mask, np.uint8)):
                if arr.shape != (length, size, size) or arr.dtype != dtype:
                    raise ValueError(f"Invalid {side} image dimensions or dtype: {path}")
            if (np.any(valid_fused > 1) or np.any(valid > valid_fused) or np.any(mask > 1)
                or np.any(fused[valid_fused == 0]) or not np.array_equal(fused[valid == 1], raw[valid == 1])):
                raise ValueError(f"Invalid {side} depth validity: {path}")
            if side == "head" and not mask[0].any():
                raise ValueError(f"Initial target is not visible: {path}")


def select_recordings(plan_path, result_dirs):
    plan = json.loads(plan_path.read_text())
    by_id = {j["id"]: j for j in plan}
    if (len(plan) != 50 or len(by_id) != 50 or len({j["actor"] for j in plan}) != 50 or
        sum(j["split"] == "validation" for j in plan) != 9 or sum(j["split"] == "train" for j in plan) != 41):
        raise ValueError("Expected 50 fixed unique episodes with the 41/9 split")
    chosen = {}
    for root in result_dirs:
        for record in json.loads((root/"progress.json").read_text()):
            i = record["job"]["id"]
            if record["job"] != by_id.get(i):
                raise ValueError(f"Record not in the frozen cohort: {root} id={i}")
            if record["status"] != "accepted":
                continue
            if i in chosen:
                raise ValueError(f"Ambiguous accepted duplicate: {i}")
            file = record["file"]
            if Path(file).name != file:
                raise ValueError("Expected a recording basename")
            chosen[i] = (record, root/file)
    return plan,chosen


def assemble(plan_path, result_dirs, output, hardlink=False):
    plan,chosen=select_recordings(plan_path,result_dirs)
    missing=sorted(j["id"] for j in plan if j["id"] not in chosen)
    if missing:
        raise ValueError(f"Missing {len(missing)} accepted episodes: {missing}")
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix=".cohort-", dir=output.parent) as tmp:
        stage = Path(tmp)/"episodes"
        stage.mkdir()
        progress = []
        for job in plan:
            i = job["id"]
            record, path = chosen[i]
            validate_episode(record, path)
            name = f"ep_{i:03d}.npz"
            if hardlink:
                os.link(path,stage/name)
            else:
                shutil.copyfile(path,stage/name)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if hashlib.sha256((stage/name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Recording changed during copy: {path}")
            progress.append(dict(record, file=name, source=str(path), sha256=digest))
        save_json(stage/"plan.json", plan)
        save_json(stage/"progress.json", progress)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assemble(args.plan, args.results, args.output)
