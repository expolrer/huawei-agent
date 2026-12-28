"""Replay a checked wine-bottle recipe only after observing safe separation."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from dataset_station import capture
from full_shelf_contact_release import execute_departure
from full_shelf_recipe_close96 import pose_distance, run_close
from full_shelf_recovery_probe import matrix
from full_shelf_supported_departure import visual_departure_check
from full_shelf_visual_probe import detect, run, sensor_views
from payload_geometry import visual_matrix


def checked_wine_recipe(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("wine recipe checksum mismatch")
    document = json.loads(raw)
    trial, = document["trials"]
    view = trial["active_view"]
    if trial["case"] != "GenericRedWineBottle" or trial["impulse"] != "nudge":
        raise ValueError("expected the frozen red wine disturbance")
    screen = view["regrasp"]
    recipe = screen["checked_recipe"]
    candidate = screen["candidates"][recipe["candidate_index"]]
    approach = candidate["approach"]
    prefix = np.asarray(view["departure"]["arm_path"], dtype=float)
    path = np.asarray(approach["arm_path_rad"], dtype=float)
    n = int(approach["departure_samples"])
    if (view["status"] != "grasp_and_hover_geometry_checked" or recipe["simulation_commands"] != 0
            or candidate["carry_preview"]["status"] != "dry_transfer_to_hover_verified"
            or approach["status"] != "open_approach_checked"
            or not 2 <= n <= 40 or prefix.shape != (n, 7)
            or path.ndim != 2 or path.shape[1] != 7 or not n < len(path) <= 300
            or not np.isfinite(path).all() or not np.array_equal(prefix, path[:n])):
        raise ValueError("recipe did not verify departure, approach and loaded return")
    checks = view["departure_hypotheses"]
    if len(checks) != 3 or not all(row["passed"] for row in checks):
        raise ValueError("recipe lacks the three checked support-departure hypotheses")
    tail = dict(candidate, approach=dict(approach, arm_path_rad=path[n:].tolist()))
    return document, recipe, prefix, tail


def physical(hold, shelf, target, before, settled, nominal, search, model, out, *, recipe, prefix, tail, planner):
    result = dict(status="wine_separation_not_admitted", independent_standing=False, closure_commands=0)
    frame = matrix(shelf)
    change, _, _ = detect(before, sensor_views(settled, np.linalg.inv(frame)), nominal, search, model)
    if "catalog_pose" not in change:
        return dict(result, reason="red wine pose could not be measured from current RGB-D")
    shift, angle = pose_distance(np.asarray(recipe["visual_pose_shelf"]), visual_matrix(change["catalog_pose"]))
    measured = hold.joints_now()
    if (shift > .001 or angle > 1.5 or np.max(abs(measured[4:11] - prefix[0])) > .0015
            or np.max(abs(measured[11:13] - recipe["measured_start_jaws_m"])) > .001):
        return dict(result, reason="live pose or archived station no longer matches the recipe",
                    refit_shift_m=shift, refit_angle_deg=angle)
    checks = visual_departure_check(hold, frame, target, change["catalog_pose"], prefix, planner)
    result["departure_hypotheses"] = checks
    if len(checks) != 3 or not all(row["passed"] for row in checks):
        return dict(result, reason="live departure is no longer collision checked")
    motion = execute_departure(hold, shelf, target, prefix)
    result["departure"] = motion
    after = hold.env.get_obs()
    capture(after, out / "wine_after_guarded_separation.npz", include_right_head=True)
    if motion["status"] != "contact_released_and_stock_stable":
        return dict(result, status="wine_separation_guarded_stop", reason=motion.get("detail"))
    report = run_close(hold, shelf, target, before, after, nominal, search, model, out,
                       recipe=dict(recipe, measured_start_arm_rad=prefix[-1].tolist()), candidate=tail,
                       planner=planner, slowdown=3, verify_occluded=True, trace_contacts=True,
                       balance_jaw=True, lift_proof=True)
    return dict(result, status=report["status"], verified_tail=report,
                closure_commands=report["closure_commands"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "out", "planner", "aligned-stations", "recipe"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--recipe-sha256", required=True)
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    archived = root / "audits/recovery_v02"
    source = a.recipe.resolve(strict=True)
    stations = a.aligned_stations.resolve(strict=True)
    if not source.is_relative_to(archived) or not stations.is_relative_to(archived):
        p.error("recipe and station must come from 29's independent experiment")
    document, recipe, prefix, tail = checked_wine_recipe(source, a.recipe_sha256)
    digest = hashlib.sha256(stations.read_bytes()).hexdigest()
    if digest != document["aligned_stations_sha256"]:
        p.error("measured station calibration differs from the frozen trajectory")
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(physical, recipe=recipe, prefix=prefix, tail=tail, planner=a.planner.resolve(strict=True)),
        published_shelf=root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work",
        aligned_stations=(stations, digest))
