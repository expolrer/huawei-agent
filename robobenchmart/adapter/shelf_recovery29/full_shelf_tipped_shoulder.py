"""Screen a shoulder grasp from the initial supported tilt, before righting."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from dataset_station import capture
from full_shelf_contact_release import execute_departure, plan_departure
from full_shelf_recovery_probe import matrix
from full_shelf_supported_departure import front_support_margin, visual_departure_check
from full_shelf_supported_transfer import screen_grasps
from full_shelf_visual_probe import detect, run, sensor_views
from recovery import Rejected


def axis_separation(hold, shelf, target, fit, points, planner, out, *, spans=(.002, .004, .006)):
    options = []
    for span in spans:
        plan = plan_departure(hold.env, shelf, target, points, planner, spans=(span,), axis_fit=fit)
        row = dict(span_m=span, plan=plan)
        options.append(row)
        if plan["status"] != "departure_path_checked":
            continue
        path = np.asarray(plan["arm_path"], dtype=float)
        checks = visual_departure_check(hold, matrix(shelf), target, fit, path, planner)
        row["depth_hypotheses"] = checks
        if len(checks) != 3 or not all(h["passed"] for h in checks):
            continue
        measured = execute_departure(hold, shelf, target, path, watch_deck=True)
        obs = hold.env.get_obs()
        capture(obs, out / "after_axis_separation.npz", include_right_head=True)
        return dict(status=measured["status"], execution=measured, options=options), obs
    return dict(status="axis_separation_not_admitted", options=options), None


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, deck_mesh, separate_first,
          staged_insertion, visual_axis_release=False, axis_span_m=None):
    frame = matrix(shelf)
    change, _, points = detect(before, sensor_views(settled, np.linalg.inv(frame)), nominal, search, model)
    result = dict(status="no_fresh_grasp_pose", observation=change, independent_standing=False)
    fit = change.get("catalog_pose")
    if fit is None or points is None:
        return result
    try:
        front = front_support_margin(deck_mesh, nominal[0, 2] + .004, fit)["deck_front_y_m"]
        departure = None
        if visual_axis_release:
            spans = (.002, .004, .006) if axis_span_m is None else (axis_span_m,)
            separation, after = axis_separation(hold, shelf, target, fit, points, planner, out, spans=spans)
            result["axis_separation"] = separation
            if separation["status"] != "contact_released_and_stock_stable":
                return dict(result, status=separation["status"])
            from full_shelf_temporal_track import observe_with_prior

            fresh, _, points = observe_with_prior(before, sensor_views(after, np.linalg.inv(frame)),
                                                   nominal, search, model, fit)
            result["after_separation_observation"] = fresh
            fit = fresh.get("catalog_pose")
            if fit is None or points is None:
                return dict(result, status="axis_separation_requires_fresh_grasp_pose")
        elif separate_first:
            plan = plan_departure(hold.env, shelf, target, points, planner, spans=(.002, .004))
            result["departure"] = plan
            if plan["status"] != "departure_path_checked":
                return dict(result, status="tipped_shoulder_departure_rejected")
            departure = np.asarray(plan["arm_path"])
            checks = visual_departure_check(hold, frame, target, fit, departure, planner)
            result["departure_hypotheses"] = checks
            if len(checks) != 3 or not all(h["passed"] for h in checks):
                return dict(result, status="tipped_shoulder_departure_unverified")
        screen = screen_grasps(hold, shelf, target, fit, points, nominal, model, planner, diagnose=True,
                               check_approach=True, approach_mode="shoulder", recenter=True, aisle_front_y=front,
                               reverse_return=True, free_return_yaw=True, axis_depth_extent=True,
                               departure_path=departure, staged_insertion=staged_insertion and departure is not None)
    except Rejected as exc:
        return dict(result, status="tipped_shoulder_geometry_rejected", reason=str(exc))
    return dict(result, status=screen["status"], regrasp=screen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("assets", "calibration", "out", "planner", "published-shelf", "aligned-stations"):
        p.add_argument("--" + field, required=True, type=Path)
    p.add_argument("--aligned-stations-sha256", required=True)
    p.add_argument("--separate-first", action="store_true")
    p.add_argument("--staged-insertion", action="store_true")
    p.add_argument("--visual-axis-release", action="store_true")
    p.add_argument("--axis-span-mm", type=int, choices=(2, 4))
    a = p.parse_args()
    if a.staged_insertion and not a.separate_first:
        p.error("staged insertion requires a verified separation prefix")
    if a.visual_axis_release and a.separate_first:
        p.error("live axis release uses a fresh observation, not the archived departure prefix")
    if a.axis_span_mm is not None and not a.visual_axis_release:
        p.error("axis span applies only to the live visual axis release")
    published = a.published_shelf.resolve(strict=True)
    scan = partial(probe, planner=a.planner.resolve(strict=True),
                   deck_mesh=published / "scene/shelf_metal_lateral_gap2.glb", separate_first=a.separate_first,
                   staged_insertion=a.staged_insertion, visual_axis_release=a.visual_axis_release,
                   axis_span_m=None if a.axis_span_mm is None else a.axis_span_mm * .001)
    run(a.assets.resolve(strict=True), a.calibration.resolve(strict=True), a.out.resolve(),
        "cuda:0", "GenericRedWineBottle", True, "nudge", scan=scan, published_shelf=published,
        aligned_stations=(a.aligned_stations.resolve(strict=True), a.aligned_stations_sha256))
