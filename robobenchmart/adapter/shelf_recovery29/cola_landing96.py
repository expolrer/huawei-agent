"""Plan and check lowering, jaw unload, and retreat for the verified cola hover."""

import argparse
from functools import partial
import hashlib
from pathlib import Path

import numpy as np

from full_shelf_contact_bump96 import OUTER_EDGE_DIRECTION, bump, detect_grasp_target
from full_shelf_recovery_probe import matrix
from full_shelf_recipe_close96 import pose_distance, require_recipe
from full_shelf_visual_probe import IMPULSES, run, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf
from wine_landing29 import dry_landing


def scan(hold, shelf, target, before, settled, nominal, search, model, out, *, recipe, candidate, planner, root):
    import trimesh

    result = dict(status="cola_setdown_not_admitted", arm_commands=0, closure_commands=0, release_commands=0)
    frame = matrix(shelf)
    observed, _, _ = detect_grasp_target(before, sensor_views(settled, np.linalg.inv(frame)), nominal, search, model,
                                          connected_depth_refit=True, extend_lateral_refit=True)
    if "catalog_pose" not in observed:
        return dict(result, reason="current RGB-D did not locate the target bottle")
    package = visual_matrix(observed["catalog_pose"])
    shift, angle = pose_distance(np.asarray(recipe["visual_pose_shelf"]), package)
    if shift > .001 or angle > 1.5:
        return dict(result, reason="current RGB-D differs from the checked removal recipe", shift_m=shift, angle_deg=angle)
    try:
        checker = SharedExitCheck(hold.env, target, frame, planner)
        shelf_root = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
        cell = cell_from_verified_shelf(shelf_root, nominal)
        checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
        if np.max(abs(checker.start[checker.indices] - recipe["measured_start_arm_rad"])) > .00015:
            raise Rejected("the current measured arm does not match the recipe station")
        carry = candidate["carry_preview"]
        closed, hover_q = checker.start.copy(), checker.start.copy()
        closed[checker.jaws] = hover_q[checker.jaws] = carry["start_closed_jaws_m"]
        closed[checker.indices] = candidate["approach"]["arm_path_rad"][-1]
        hover_q[checker.indices] = carry["arm_path_rad"][-1]
        asset = root / "shelf_recovery_assets_v01/shelf/scene/bottles/CocaColaPETProxy.glb"
        mesh = trimesh.load(asset, force="scene").to_mesh()
        mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
        landing = dry_landing(checker, package, closed, np.asarray(carry["hover_pose_shelf"]),
                              hover_q, model, mesh, cell.floor, cell.front, diagonal_retreat=True)
    except Rejected as exc:
        return dict(result, reason=str(exc))
    admitted = landing["status"] == "wine_landing_and_open_retreat_geometry_checked"
    return dict(result, status="cola_setdown_geometry_checked" if admitted else "cola_setdown_geometry_rejected",
                landing=landing, calibrated_shelf_level_m=cell.floor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "aligned-stations", "recipe", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--recipe-sha256", required=True)
    a = parser.parse_args()
    root = a.root.resolve(strict=True)
    station = a.aligned_stations.resolve(strict=True)
    path = a.recipe.resolve(strict=True)
    if not station.is_relative_to(root / "runs_96") or not path.is_relative_to(root / "runs_96"):
        parser.error("recipe and calibration must come from the current 96 installation")
    document, recipe, candidate = require_recipe(path, a.recipe_sha256, "cola", "cola_outer_edge")
    digest = hashlib.sha256(station.read_bytes()).hexdigest()
    if digest != document["aligned_stations_sha256"]:
        parser.error("the measured station differs from the recipe")
    IMPULSES["cola_outer_edge"] = (0., 0.)
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", a.out.resolve(),
        "cuda:0", "cola", True, "cola_outer_edge",
        scan=partial(scan, recipe=recipe, candidate=candidate, root=root,
                     planner=root / "recovery_full_shelf.Je35cnRJ/frozen_fixture/frame_consistent_planner.py"),
        published_shelf=root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work",
        aligned_stations=(station, digest),
        disturbance=partial(bump, speed_budget=None, horizontal_direction=OUTER_EDGE_DIRECTION))
