"""Offline only: measure anchored search expansion, never issue robot commands."""
import json
from pathlib import Path

import numpy as np

from full_shelf_visual_probe import VIEWS, detect
from radial_pose import RadialProfile


def read_views(path, shelf):
    with np.load(path) as z:
        result = {}
        for k in VIEWS:
            intrinsic = z[k+"_intrinsic_cv"].astype(float)
            intrinsic[:2, 2] -= .5
            depth = np.rint(z[k+"_depth_m"]*1000).astype(float)*.001
            result[k] = (depth, z[k+"_rgb"], intrinsic, shelf @ z[k+"_world_from_camera_cv"])
        return result


def compare(folder, trial, profile):
    shelf = np.array(trial["shelf_from_world"])
    a = read_views(folder/"upright.npz", shelf)
    b = read_views(folder/"disturbed_100.npz", shelf)
    n, s = [np.array(trial[k+"_box_shelf_m"]) for k in ("nominal", "search")]
    old, pixels, cloud = detect(a, b, n, s)
    record = trial["samples"][-1]
    if old["status"] != record["status"] or len(pixels) != record.get("selected_points", 0):
        raise ValueError("original candidate mismatch")
    if not pixels or record.get("catalog_pose"):
        return ["original", len(pixels), bool(record.get("catalog_pose"))]
    s[:, 0] += np.array([-1, 1])*profile.z[-1]
    new, expanded, xyz = detect(a, b, n, s, profile)
    if not set(pixels).issubset(expanded):
        return ["identity unresolved"]
    # Ground truth enters only after both detections, for scoring.
    ref = np.array(trial["fixture_audit_only"]["settled"])
    axis = ref[:3, 2]
    row = [len(pixels), len(expanded), *[round(float(np.ptp(c @ axis))*1000, 2)
                                       for c in (cloud, xyz)]]
    local = (xyz-ref[:3, 3]) @ ref[:3, :3]
    radius = np.linalg.norm(local[:, :2], axis=1)
    residual = profile.residual(np.column_stack((local[:, 2], radius)))
    original = set(pixels)
    added = residual[[p not in original for p in expanded]]
    row.append(round(float(added.max())*1000, 3) if added.size else None)
    if "catalog_pose" not in new:
        return row + [new.get("catalog_pose_rejection", new["status"])]
    fit = new["catalog_pose"]
    err = np.linalg.norm(ref[:3, 3]-fit["origin_m"])*1000
    deg = np.degrees(np.arccos(np.clip(axis @ fit["upright"]/np.linalg.norm(axis), -1, 1)))
    return row + [round(float(err), 3), round(float(deg), 3)]


if __name__ == "__main__":
    assets = Path("../../../shelf_recovery_assets_v01/shelf/scene/bottles")
    for i in range(5):
        d = Path(f"fixture_{i}/vision")
        for t in json.loads((d/"full_shelf_visual_readback.json").read_text())["trials"]:
            key = t["case"]
            model = RadialProfile.from_glb(assets/(key+".glb"))
            print(i, key, compare(d/(key+"_tip"), t, model))
