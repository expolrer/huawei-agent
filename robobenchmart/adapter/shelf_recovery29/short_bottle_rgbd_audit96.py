"""Audit an open-side crop against saved measured RGB-D before any new manipulation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from full_shelf_recovery_probe import checked
from radial_pose import RadialProfile
from short_bottle_trial96 import CASE, STATION96, outward_refit


def frame(path, shelf_from_world):
    with np.load(path, allow_pickle=False) as n:
        views = {}
        for name in ("head", "wrist", "right_head"):
            k = np.asarray(n[f"{name}_intrinsic_cv"], dtype=float).copy()
            k[:2, 2] -= .5
            views[name] = (n[f"{name}_depth_m"], n[f"{name}_rgb"], k,
                           shelf_from_world @ n[f"{name}_world_from_camera_cv"])
    return views


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    report = json.loads(checked(a.report, a.sha256))
    t, = report["trials"]
    if (t["case"], t["slot"], report.get("aligned_stations_sha256")) != (CASE, [4, 12, 1], STATION96):
        p.error("expected the archived right-edge yoghurt-bottle experiment")
    scene = a.report.parent / f"{CASE}_{t['impulse']}"
    upright, moved = (scene / f for f in ("upright.npz", "disturbed_080.npz"))
    transform = np.asarray(t["shelf_from_world"])
    asset = Path(report["catalog_source"]["path"])
    model = RadialProfile.from_glb(asset)
    pose, pixels, box = outward_refit(frame(upright, transform), frame(moved, transform),
                                     np.asarray(t["nominal_box_shelf_m"]), np.asarray(t["search_box_shelf_m"]), model)
    sha = {q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in (upright, moved, asset)}
    a.out.write_text(json.dumps(dict(no_robot_motion=True, observation=pose, observed_samples=len(pixels),
                                     crop_shelf_m=np.asarray(box).tolist(), input_sha256=sha),
                                allow_nan=False, indent=2) + "\n", encoding="utf-8")
