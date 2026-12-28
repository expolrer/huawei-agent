"""Replay external disturbances offline; never call a motion planner."""
import json
from pathlib import Path

import numpy as np
import trimesh

from audit_can_axis import FRAMES, Meridian, track
from audit_search_extent import read_views
from audit_shape_falls import inspect_trial
from full_shelf_visual_probe import package_asset
from recovery import Rejected


def evaluate(folder, trial, model, *, frontal=False):
    shelf = np.array(trial["shelf_from_world"])
    def read(k):
        return read_views(folder/(k+".npz"), shelf)
    before = read("upright")
    frames = {k: read(k) for k in FRAMES}
    try:
        fit, cloud = track(before, frames, np.array(trial["nominal_box_shelf_m"]),
                           np.array(trial["search_box_shelf_m"]), model, frontal=frontal)
    except Rejected as exc:
        return str(exc)
    last = trial["samples"][-1]
    if last["tick"] != 100:
        raise ValueError("missing final observation")
    origin = np.asarray(last["target_root_shelf_m"])
    axis = np.array(fit["upright"])
    error = np.linalg.norm(origin-fit["origin_m"])*1000
    # Never expose actor IDs or pose labels to the tracker.
    truth = json.loads((folder/"posthoc_geometry.json").read_bytes())
    ref = np.array(truth["poses"][truth["target"]])
    if (truth["target"] != trial["neighbor_audit"]["target"] or len(truth["poses"]) != 108
            or np.linalg.norm(ref[:3, 3]-origin) > 1e-6):
        raise ValueError("wrong scoring pose")
    normal = ref[:3, 2]/np.linalg.norm(ref[:3, 2])
    angle = np.degrees(np.arccos(np.clip(axis @ normal, -1, 1)))
    local = (cloud-origin) @ ref[:3, :3]
    dist = model.residual(np.column_stack((local[:, 2], np.linalg.norm(local[:, :2], axis=1))))
    return [len(cloud), *np.round([error, angle, 1000*dist.max()], 4).tolist()]


def survey(job, assets, *, frontal=False):
    vision = job/"vision"
    doc = json.loads((vision/"full_shelf_visual_readback.json").read_bytes())
    if (doc["loaded_product_actors"] != 108 or doc["row_gap3"]["counts"] != [36]*3
            or doc["aligned_stations_sha256"] != "4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9"):
        raise ValueError("scene mismatch")
    cases = set()
    for t in doc["trials"]:
        sku = t["case"]
        if not sku.endswith("Can") or sku == "DuffBeerCan":
            continue
        mesh = trimesh.load(package_asset(assets, sku), force="mesh")
        model = Meridian.from_rings(mesh)
        if len(model.z) != 9 or sku in cases:
            raise ValueError(sku)
        cases.add(sku)
        e, h = t["station"]["max_readback_errors"], t["hold"]
        if not (0 <= e["joint_max_abs"] <= 1e-5 and 0 <= e["base_translation_m"] <= 1e-5
                and 0 <= e["base_rotation_deg"] <= .002 and h["physics_steps"] == 160
                and 0 <= h["base_max_m"] <= .00025 and 0 <= h["base_max_deg"] <= .03
                and 0 <= h["arm_tracking_max_rad"] <= .015 and 0 <= h["station_joint_max_abs"] <= .00025):
            raise ValueError((sku, "station drift"))
        verdict = inspect_trial(t, vision)
        if verdict == "incomplete":
            raise ValueError((sku, verdict))
        yield sku, verdict, evaluate(vision/(sku+"_tip"), t, model, frontal=frontal)
    if len(cases) != 12:
        raise ValueError("missing cases")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontal", action="store_true")
    parser.add_argument("jobs", nargs="+")
    args = parser.parse_args()
    for arg in args.jobs:
        base = Path(arg).resolve()
        for row in survey(base, base.parents[2]/"shelf_recovery_assets_v01", frontal=args.frontal):
            print(base.name, *row)
