"""Test supported grasp opportunities before completing wine-bottle righting."""

import argparse
from functools import partial
import hashlib
from pathlib import Path

import numpy as np

from dataset_station import capture
from full_shelf_inward_support import probe_inward_roll
from full_shelf_recovery_probe import matrix
from full_shelf_supported_pivot import test_pivot
from full_shelf_visual_probe import run
from payload_geometry import visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf
from wine_neck_handoff29 import STATIONS_SHA, candidate, physical_close


def intercept(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, published):
    frame = matrix(shelf)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    hold.shelf_arm_frames = ShelfArmFrames(checker, cell_from_verified_shelf(published, nominal))
    pivot = test_pivot(hold, shelf, target, before, settled, nominal, search, model, out, planner=planner,
                       execute=True, max_corrections=14, precise_righting=True)
    examined = []
    result = dict(status=pivot["status"], prior=pivot, independent_standing=False, closure_commands=0,
                  grasp_checkpoints=examined)
    if pivot["status"] != "visual_upright_candidate_requires_supported_release":
        return result

    def check(stage, fit):
        current = SharedExitCheck(hold.env, target, frame, planner)
        try:
            geometry = candidate(current, visual_matrix(fit), model)
        except Rejected as exc:
            geometry = dict(status="stationary_pads_not_admitted", reason=str(exc))
        examined.append(dict(roll_stage=stage, latest_rgbd_pose=fit, geometry=geometry))
        if geometry["status"] != "stationary_pads_geometry_verified":
            return None
        closed = physical_close(hold, shelf, target, np.asarray(geometry["jaw_path_m"]), current)
        capture(hold.env.get_obs(), out / f"handoff_stage_{stage:02}.npz", include_right_head=True)
        return dict(closed, roll_stage=stage)

    fit = pivot["steps"][-1]["observation"]["catalog_pose"]
    if (handoff := check(0, fit)) is not None:
        return dict(result, handoff=handoff, status=handoff["status"], closure_commands=handoff["closure_commands"])
    return probe_inward_roll(hold, shelf, target, before, nominal, search, model, out, fit=fit, planner=planner,
                             result=result, roll_steps=9, deck_mesh=None, normal_rest=False, on_supported_pose=check)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    root = args.root.resolve(strict=True)
    stations = args.aligned_stations.resolve(strict=True)
    if hashlib.sha256(stations.read_bytes()).hexdigest() != STATIONS_SHA:
        p.error("requires the frozen 29 station alignment")
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", args.out.resolve(),
        "cuda:0", "GenericRedWineBottle", True, "nudge", published_shelf=shelf,
        aligned_stations=(stations, STATIONS_SHA),
        scan=partial(intercept, planner=args.planner.resolve(strict=True), published=shelf))


if __name__ == "__main__":
    main()
