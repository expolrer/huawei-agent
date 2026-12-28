"""Check the unchanged front-stop detector on an upright RGB-D reference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from run_depth_grasp_front_stop_vision import CAMERAS, PickVision


def read_legacy_frame(path):
    frame = {}
    with np.load(path, allow_pickle=False) as obs:
        for cam in CAMERAS:
            depth = obs[cam + "_depth_m"]
            if not np.isfinite(depth).all() or np.any(depth < 0) or np.max(depth) > 65.535:
                raise ValueError("invalid saved metric depth")
            frame[cam + "_depth_raw_mm"] = np.rint(depth * 1000.).astype(np.uint16)
            frame[cam + "_intrinsic_cv"] = obs[cam + "_intrinsic_cv"]
            frame[cam + "_cam2world_gl"] = obs[cam + "_world_from_camera_cv"] @ np.diag([1., -1., -1., 1.])
    return frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--slot", type=Path, required=True)
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with np.load(args.slot, allow_pickle=False) as poses:
        stop = poses["world_from_slot"]
    mesh = trimesh.load(args.asset, force="scene").to_mesh()
    bounds = dict(collision_min_m=mesh.bounds[0], collision_max_m=mesh.bounds[1])
    tracker = PickVision(bounds, stop)
    result = tracker.read(read_legacy_frame(args.reference))
    report = dict(mode="pre_disturbance_upright_detector_check_only", stock=args.asset.stem,
                  camera_source=str(args.reference), calibrated_stop_file=str(args.slot),
                  reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                  used_actor_pose=False, executed_grasp=False, detector=result)
    with args.out.open("x", encoding="utf-8") as dest:
        json.dump(report, dest, default=lambda x: np.asarray(x).tolist(), indent=2)
        dest.write("\n")
    print(args.asset.stem, result.get("status"), result.get("lock"), args.out)


if __name__ == "__main__":
    main()
