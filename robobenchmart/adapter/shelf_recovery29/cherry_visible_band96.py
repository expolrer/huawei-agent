"""Find an axial can grasp in the fixed RGB-D views without moving the wrist to observe."""

import argparse
from functools import partial
import hashlib
from pathlib import Path

import numpy as np

from cherry_end_view96 import axial_support
from full_shelf_contact_bump96 import bump, detect_grasp_target
from full_shelf_recovery_probe import matrix
from full_shelf_supported_transfer import screen_grasps
from full_shelf_visual_probe import IMPULSES, run, sensor_views
from payload_geometry import visual_matrix
from screen_reverse_jaw_roll96 import probe as roll_probe


def visible_bands(points, center, axis):
    bands, picked = [], []
    for end in (1, -1):
        first = None
        for distance in (.019, .016, .013, .010, .007):
            offset = end * distance
            support = axial_support(points, center, axis, offset)
            bands.append(dict(offset_m=offset, point_count=support))
            if support >= 12 and first is None:
                first = offset
        if first is not None:
            picked.append((first, -float(end)))
    return bands, picked


def alternate_steered_bands(bands):
    requested = ((.013, -1.), (-.019, 1.))
    visible = {row["offset_m"] for row in bands if row["point_count"] >= 12}
    return [(offset, side) for offset, side in requested if offset in visible]


def scan(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, deck_mesh, preview_release,
         closer_landing, remaining_grasps, terminal_reseat, steer_release=False, closer_steered_landing=False,
         alternate_steered_grasps=False, clock_steered_grasp=False, scan_release_window=False, inboard_detour=False,
         resume_inboard_roll=False):
    frame = matrix(shelf)
    observed, _, points = detect_grasp_target(before, sensor_views(settled, np.linalg.inv(frame)), nominal, search, model)
    report = dict(status="no_supported_visible_can_end", observation=observed, arm_commands=0, closure_commands=0,
                  trials=[])
    fit = observed.get("catalog_pose")
    if fit is None or points is None:
        return report
    axis = np.asarray(fit["upright"])
    center = np.asarray(fit["origin_m"]) + .5 * model.z[-1] * axis
    bands, picked = visible_bands(points, center, axis)
    report["bands"] = bands
    if alternate_steered_grasps:
        picked = alternate_steered_bands(bands)
    positive_end_only = closer_landing or remaining_grasps or terminal_reseat or (steer_release and not alternate_steered_grasps)
    for offset, side in picked:
        if positive_end_only and offset != .016:
            continue
        checked = screen_grasps(hold, shelf, target, fit, points, nominal, model, planner, diagnose=True,
                                check_approach=True, approach_mode="deep_pad", recenter=True, approach_hint=(offset, side))
        qualified = [(i, row) for i, row in enumerate(checked["candidates"]) if row.get("matched_pads")
                     and row.get("approach", {}).get("status") == "open_approach_checked"]
        trial = dict(offset_m=offset, jaw_side=side, grasp_screen=checked, qualified=[i for i, _ in qualified])
        report["trials"].append(trial)
        if not qualified:
            continue
        # Keep the next verification bounded and favor observed contacts near the center of both pads.
        qualified.sort(key=lambda item: item[1].get("furthest_contact_from_pad_midline_m", float("inf")))
        if closer_landing:
            qualified = [(i, row) for i, row in qualified if i == 7 and row.get("approach_angle_deg") == -57.]
            if not qualified:
                trial["release_comparison"] = "the previously checked near-end approach did not reproduce"
                continue
        if remaining_grasps:
            reviewed = {1: (-60., .50), 8: (-57., .54), 9: (-57., .57)}
            qualified = [(i, row) for i, row in qualified if reviewed.get(i) == (
                row.get("approach_angle_deg"), row.get("insertion_radius_fraction"))]
            if not qualified:
                trial["release_comparison"] = "none of the remaining reviewed end-biased approaches reproduced"
                continue
        if terminal_reseat or (steer_release and not alternate_steered_grasps):
            qualified = [(i, row) for i, row in qualified if i == 9 and row.get("approach_angle_deg") == -57.
                         and row.get("insertion_radius_fraction") == .57]
            if not qualified:
                trial["release_comparison"] = "the reviewed deeper end approach did not reproduce"
                continue
        verified = roll_probe(hold, shelf, target, before, settled, nominal, search, model, out, planner=planner,
                              deck_mesh=deck_mesh, reference=visual_matrix(fit), candidates=qualified[:3 if remaining_grasps else 2],
                              extra_lateral=False, test_reseat=terminal_reseat, test_axis_turn=False, axis_release_bracket=False,
                              preview_end_release=preview_release, closer_landing=closer_landing, reseat_setback_m=.006,
                              steer_release=steer_release, closer_steered_landing=closer_steered_landing,
                              alternate_steered_grasps=alternate_steered_grasps, clock_steered_grasp=clock_steered_grasp,
                              scan_release_window=scan_release_window, inboard_detour=inboard_detour,
                              resume_inboard_roll=resume_inboard_roll)
        trial["supported_roll"] = verified
        if verified["status"] == "reverse_jaw_roll_geometry_checked":
            return dict(report, status="visible_band_supported_roll_geometry_checked")
        if verified["status"] in ("reverse_jaw_roll_release_geometry_checked", "reverse_jaw_reseat_release_geometry_checked"):
            return dict(report, status="visible_band_supported_release_geometry_checked")
        report["status"] = "visible_band_grasp_checked_roll_rejected"
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--preview-release", action="store_true")
    p.add_argument("--closer-landing", action="store_true")
    p.add_argument("--remaining-grasps", action="store_true")
    p.add_argument("--terminal-reseat", action="store_true")
    p.add_argument("--steer-release", action="store_true")
    p.add_argument("--closer-steered-landing", action="store_true")
    p.add_argument("--alternate-steered-grasps", action="store_true")
    p.add_argument("--clock-steered-grasp", action="store_true")
    p.add_argument("--scan-release-window", action="store_true")
    p.add_argument("--inboard-detour", action="store_true")
    p.add_argument("--resume-inboard-roll", action="store_true")
    a = p.parse_args()
    if a.closer_landing and not a.preview_release:
        p.error("closer landing requires complete release clearance validation")
    if a.remaining_grasps and (not a.preview_release or a.closer_landing):
        p.error("remaining grasp comparison requires release preview without a changed landing window")
    if a.terminal_reseat and (not a.preview_release or a.closer_landing or a.remaining_grasps):
        p.error("terminal reseat requires independent release verification of the best deep grasp")
    if a.steer_release and (not a.preview_release or a.closer_landing or a.remaining_grasps or a.terminal_reseat):
        p.error("deck steering is an independent geometry comparison")
    if a.closer_steered_landing and not a.steer_release:
        p.error("closer steered landing requires the previously checked steering settings")
    if a.alternate_steered_grasps and (not a.steer_release or a.closer_steered_landing):
        p.error("alternate axial grasps must keep the reviewed steering and original setback")
    if a.clock_steered_grasp and (not a.steer_release or a.closer_steered_landing or a.alternate_steered_grasps):
        p.error("clocking comparison must preserve the reviewed grasp band, steering and setback")
    if a.scan_release_window and (not a.steer_release or a.closer_steered_landing or a.alternate_steered_grasps
                                  or a.clock_steered_grasp):
        p.error("release window comparison must keep the reviewed steering, grasp band and setback")
    if a.inboard_detour and (not a.steer_release or a.closer_steered_landing or a.alternate_steered_grasps
                            or a.clock_steered_grasp or a.scan_release_window):
        p.error("inboard detour requires only the reviewed steering, grasp band and setback")
    if a.resume_inboard_roll and not a.inboard_detour:
        p.error("resumed rolling needs the checked partial inboard detour")
    root, stations = a.root.resolve(strict=True), a.aligned_stations.resolve(strict=True)
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    profile = "cherry_pivot_threshold"
    IMPULSES[profile] = 0., 0.
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "CherrySodaCan", True, selected_impulse=profile,
        scan=partial(scan, planner=root / "recovery_full_shelf.Je35cnRJ/frozen_fixture/frame_consistent_planner.py",
                     deck_mesh=shelf / "scene/shelf_metal_lateral_gap2.glb", preview_release=a.preview_release,
                     closer_landing=a.closer_landing, remaining_grasps=a.remaining_grasps,
                     terminal_reseat=a.terminal_reseat, steer_release=a.steer_release,
                     closer_steered_landing=a.closer_steered_landing,
                     alternate_steered_grasps=a.alternate_steered_grasps, clock_steered_grasp=a.clock_steered_grasp,
                     scan_release_window=a.scan_release_window, inboard_detour=a.inboard_detour,
                     resume_inboard_roll=a.resume_inboard_roll),
        published_shelf=shelf, aligned_stations=(stations, hashlib.sha256(stations.read_bytes()).hexdigest()),
        disturbance=partial(bump, speed_budget=None))
