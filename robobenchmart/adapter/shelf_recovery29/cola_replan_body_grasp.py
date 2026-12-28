"""Replan the cola body grasp on the current host and verify admitted contact."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

from full_shelf_contact_bump96 import OUTER_EDGE_DIRECTION, bump, dry_grasp
from full_shelf_recipe_close96 import run_close
from full_shelf_visual_probe import IMPULSES, run


STATIONS = {
    "29": "4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9",
    "96": "f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878",
}


def body_grasp(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, published,
               side, band_m, front_entry=False, approach_only=False, observe_station_only=False):
    screen = dry_grasp(hold, shelf, target, before, settled, nominal, search, model, out, planner=planner,
                       approach_mode="bottle_front_band" if front_entry else "pad_depth", recenter=True,
                       deck_mesh=published / "scene/shelf_metal_lateral_gap2.glb", reverse_return=True,
                       free_return_yaw=True, connected_depth_refit=True, extend_lateral_refit=True,
                       approach_hint=(band_m, side), axis_depth_extent=True, lateral_recenter=True,
                       raise_during_withdrawal=True, left_post_clearance_m=-1.202, search_retreat_corridor=True,
                       staged_insertion=True, shelf_cell_root=published, long_staging=True)
    result = dict(screen, independent_standing=False, approach_commands=0, closure_commands=0,
                  planned_axial_offset_m=band_m, planned_jaw_side=side, front_entry=front_entry)
    recipe = screen.get("grasp_screen", {}).get("checked_recipe")
    if screen["status"] != "grasp_and_hover_geometry_checked" or not recipe:
        return result

    # Persist the checked candidate before the physical probe starts.
    (out / "replanned_geometry.json").write_text(json.dumps(screen, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    candidate = screen["grasp_screen"]["candidates"][recipe["candidate_index"]]
    closed = run_close(hold, shelf, target, before, settled, nominal, search, model, out, recipe=recipe,
                       candidate=candidate, planner=planner, slowdown=3, verify_occluded=True,
                       trace_contacts=True, balance_jaw=not approach_only, lift_proof=not approach_only,
                       approach_only=approach_only, connected_refit=True,
                       observe_station_only=observe_station_only, matched_observation_control=observe_station_only,
                       shelf_cell_root=published, trace_neighbor_id="CocaColaPETProxy:0:1:0:2")
    return dict(result, physical=closed, status=closed["status"], approach_commands=closed["approach_commands"],
                closure_commands=closed["closure_commands"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--host", required=True, choices=STATIONS)
    parser.add_argument("--jaw-side", required=True, type=float, choices=(-1., 1.))
    parser.add_argument("--band-mm", type=int, choices=(-19, 0, 19), default=19)
    parser.add_argument("--front-entry", action="store_true")
    args = parser.parse_args()
    if args.front_entry and args.band_mm != 0:
        parser.error("front entry uses the center bottle band")
    root = args.root.resolve(strict=True)
    stations = args.aligned_stations.resolve(strict=True)
    if hashlib.sha256(stations.read_bytes()).hexdigest() != STATIONS[args.host]:
        parser.error("station alignment does not match the selected server")
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    profile = "cola_outer_edge"
    IMPULSES[profile] = (0., 0.)
    try:
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", args.out.resolve(),
            "cuda:0", "cola", True, profile, published_shelf=published, aligned_stations=(stations, STATIONS[args.host]),
            scan=partial(body_grasp, planner=args.planner.resolve(strict=True), published=published,
                         side=args.jaw_side, band_m=.001 * args.band_mm, front_entry=args.front_entry),
            disturbance=partial(bump, speed_budget=None, horizontal_direction=OUTER_EDGE_DIRECTION))
    finally:
        del IMPULSES[profile]


if __name__ == "__main__":
    main()
