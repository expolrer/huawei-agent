"""Compare grounded Coke release jaw widths without running the robot."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import trimesh

from carry_check import contact_depths
from cola_replan_body_grasp import STATIONS
from full_shelf_recovery_probe import checked, matrix
from full_shelf_visual_probe import IMPULSES, run
from recovery import Rejected
from screen_roll_release96 import near_upright_settling_samples, outward_retreat_ik
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf, require_arm_frames
from wine_landing29 import release_floor_gate, screen_deck_release, separating_pad_load


def scan(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, published, row, asset):
    checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
    cell = cell_from_verified_shelf(published, nominal)
    checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    mesh = trimesh.load(asset, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    grasp = checker.start.copy()
    opened = grasp.copy()
    grasp[checker.indices] = opened[checker.indices] = row["lowering_arm_rad"][-1]
    anchor = np.asarray(row["landing_pose_shelf"])
    result = dict(status="grounded_jaw_range_not_found", arm_commands=0, release_commands=0,
                  tested=[], geometry_only=True, opening_terminal_m=opened[checker.jaws].tolist())
    family, settling = [], []
    for dx, dy in ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001)):
        variant = anchor.copy()
        variant[:2, 3] += [dx, dy]
        release_floor_gate(variant, mesh, cell.front, cell.floor)
        family.append(variant)
        settling.append(near_upright_settling_samples(variant, model.support_points(96)))
    try:
        retreat = outward_retreat_ik(checker, anchor, opened, distance_m=.025, lateral_m=.004, lift_m=.004, yaw_deg=-8.)
        require_arm_frames(checker, opened[checker.indices], retreat, result)
        eligible = []
        for width in np.arange(390., 339., -1.) / 10000.:
            entry = dict(single_jaw_m=float(width), variants=[])
            result["tested"].append(entry)
            grasp[checker.jaws] = width
            for variant in family:
                checker.place(variant, grasp)
                hits = contact_depths(checker.world)
                witness = dict(hits=[dict(pair=list(pair), depth_m=float(depth)) for pair, depth in hits.items()])
                entry["variants"].append(witness)
                try:
                    separating_pad_load(None, hits, checker.label)
                    witness["bilateral"] = True
                except Rejected as exc:
                    witness.update(bilateral=False, reason=str(exc))
            if all(w["bilateral"] for w in entry["variants"]):
                eligible.append(width)
        result["stationary_open_admissible_range_m"] = [float(w) for w in eligible]
        result["release_checks"] = []
        for width in eligible[:4]:
            grasp[checker.jaws] = width
            release = screen_deck_release(checker, grasp, settling, opened[checker.jaws], retreat, mesh,
                                          cell.front, cell.floor)
            result["release_checks"].append(dict(single_jaw_m=float(width), evidence=release))
            if release["status"] == "grounded_release_geometry_checked":
                return dict(result, status="grounded_jaws_and_retreat_geometry_checked",
                            target_single_jaw_m=float(width), retreat_arm_rad=retreat.tolist())
    except Rejected as exc:
        return dict(result, reason=str(exc))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "planner", "aligned-stations", "recipe"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--recipe-sha256", required=True)
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    stations = STATIONS["96"]
    source = json.loads(checked(a.recipe, a.recipe_sha256))
    trial, = source["trials"]
    if (trial["case"], trial["slot"], source["aligned_stations_sha256"]) != ("cola", [2, 1, 1], stations):
        p.error("the scan requires the calibrated 96 cola landing report")
    row = trial["active_view"]["landing"]["attempts"][0]
    if not any(r.get("release_status") for r in row["retreat_candidates"]):
        p.error("the archived release had no verified arm retreat")
    asset = root / "shelf_recovery_assets_v01/shelf/scene/bottles/CocaColaPETProxy.glb"
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    profile = "cola_grounded_jaw96"
    IMPULSES[profile] = (0., 0.)
    try:
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", a.out.resolve(),
            "cuda:0", "cola", True, profile,
            scan=partial(scan, planner=a.planner.resolve(strict=True), published=published, row=row, asset=asset),
            aligned_stations=(a.aligned_stations, stations), published_shelf=published, disturbance=lambda *_: None)
    finally:
        del IMPULSES[profile]


if __name__ == "__main__":
    main()
