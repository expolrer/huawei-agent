"""Try recovery after a single shoulder impulse, with unchanged shelf and stations."""

import argparse
from functools import partial
import hashlib
from pathlib import Path

import numpy as np

from full_shelf_contact_bump96 import detect_grasp_target, dry_grasp, pivot_speed_budget
from full_shelf_contact_release import scene_contacts
from full_shelf_recipe_close96 import run_close
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import IMPULSES, run, sensor_views
from payload_geometry import visual_matrix
from shelf_arm_frames import cell_from_verified_shelf
from cola_replan_body_grasp import STATIONS


PROFILES = {
    "wine_inboard_oblique": ("GenericRedWineBottle", (.48, .88), 1.00),
    "wine_inboard_deep": ("GenericRedWineBottle", (-.20, .98), 1.19),
    "wine_shelf_side": ("GenericRedWineBottle", (1., .10), 1.70),
    "cola_inboard_oblique": ("cola", (.55, .83), 1.00),
    "cola_inboard_deep": ("cola", (.10, .99), 1.19),
    "cola_aisle_oblique": ("cola", (-.81, -.59), 1.28),
}


def shoulder_impulse(nominal, horizontal, scale, *, height_fraction=.84):
    """Put the impulse line through the cylindrical surface facing the impact."""
    bounds = np.asarray(nominal) + [[.004] * 3, [-.004] * 3]
    height = float(bounds[1, 2] - bounds[0, 2])
    radius = float((bounds[1, 0] - bounds[0, 0]) / 2.)
    if (not .05 <= height <= .45 or not .01 <= radius <= .10 or not 1. <= scale <= 1.70
            or height_fraction not in (.22, .84)):
        raise ValueError("outside the frozen diagnostic impulse family")
    direction = np.array(horizontal, dtype=float)
    if direction.shape != (2,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-6:
        raise ValueError("invalid impulse direction")
    direction /= np.linalg.norm(direction)
    point = bounds.mean(axis=0)
    point[:2] -= radius * direction
    point[2] = bounds[0, 2] + height_fraction * height
    return point, np.r_[direction * pivot_speed_budget(height, radius) * scale, 0.]


def disturb(rigid, frame, nominal, tick, *, direction, scale, strength=1., height_fraction=.84):
    if tick != 1:
        return None
    if not .25 <= strength <= 1.:
        raise ValueError("relative bump strength is outside the reviewed fixture range")
    point, speed = shoulder_impulse(nominal, direction, scale, height_fraction=height_fraction)
    impulse = strength * speed * float(rigid.get_mass())
    rigid.add_force_at_point((frame[:3, :3] @ impulse).astype(np.float32),
                             (frame[:3, :3] @ point + frame[:3, 3]).astype(np.float32), mode="impulse")
    return dict(tick=tick, contact_position_shelf_m=point.tolist(),
                impulse_shelf_ns=impulse.tolist(), calibrated_speed_scale=scale * strength,
                impact_height_fraction=height_fraction)


def recovery_admission(pose, cell):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("invalid camera pose")
    x, y, z = pose[:3, 3]
    tilt = float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.))))
    return 8. < tilt <= 85. and cell.x_min <= x <= cell.x_max and cell.front <= y <= cell.back and (
        cell.floor - .008 <= z <= cell.floor + .030), tilt


def try_recovery(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, published):
    from full_shelf_active_view import entity_names

    frame = matrix(shelf)
    observation, _, _ = detect_grasp_target(
        before, sensor_views(settled, np.linalg.inv(frame)), nominal, search, model,
        connected_depth_refit=True, dense_front_refit=True,
    )
    result = dict(status="no_fresh_pose", observation=observation, approach_commands=0,
                  closure_commands=0, independent_standing=False)
    fit = observation.get("catalog_pose")
    if fit is None:
        return result
    cell = cell_from_verified_shelf(published, nominal)
    admitted, tilt = recovery_admission(visual_matrix(fit), cell)
    result["measured_tilt_deg"] = tilt
    if not admitted:
        return dict(result, status="disturbance_outside_recovery_admission")
    target_names, deck_names = entity_names(target), entity_names(shelf)
    robot_names = {name for link in hold.robot.get_links() for name in entity_names(link)}
    target_contacts = [pair for pair in scene_contacts(hold.env) if target_names.intersection(pair)]
    result["initial_contacts"] = target_contacts
    if (not any(deck_names.intersection(pair) for pair in target_contacts)
            or any(robot_names.intersection(pair) for pair in target_contacts)):
        return dict(result, status="requires_deck_contact_without_reset_arm_support")
    dry = dry_grasp(
        hold, shelf, target, before, settled, nominal, search, model, out, planner=planner,
        approach_mode="pad_depth", recenter=True, reverse_return=True, free_return_yaw=True,
        connected_depth_refit=True, axis_depth_extent=True, dense_front_refit=True,
        staged_insertion=True, shelf_cell_root=published,
    )
    result["screen"] = dry
    if dry["status"] != "grasp_and_hover_geometry_checked":
        return dict(result, status=dry["status"])
    screen = dry["grasp_screen"]
    recipe = screen["checked_recipe"]
    candidate = screen["candidates"][recipe["candidate_index"]]
    physical = run_close(
        hold, shelf, target, before, settled, nominal, search, model, out, recipe=recipe,
        candidate=candidate, planner=planner, slowdown=3, verify_occluded=True, trace_contacts=True,
        balance_jaw=True, lift_proof=True, connected_refit=True, dense_front_refit=True,
        shelf_cell_root=published,
    )
    return dict(result, physical=physical, status=physical["status"],
                approach_commands=physical["approach_commands"], closure_commands=physical["closure_commands"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--profile", required=True, choices=PROFILES)
    a = p.parse_args()
    case, direction, scale = PROFILES[a.profile]
    station = a.aligned_stations.resolve(strict=True)
    expected = STATIONS["29" if case == "GenericRedWineBottle" else "96"]
    if hashlib.sha256(station.read_bytes()).hexdigest() != expected:
        p.error("the station does not match the parent's frozen shelf calibration")
    root = a.root.resolve(strict=True)
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    IMPULSES[a.profile] = (0., 0.)
    try:
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", a.out.resolve(),
            "cuda:0", case, True, a.profile, published_shelf=published, aligned_stations=(station, expected),
            scan=partial(try_recovery, planner=a.planner.resolve(strict=True), published=published),
            disturbance=partial(disturb, direction=direction, scale=scale))
    finally:
        del IMPULSES[a.profile]


if __name__ == "__main__":
    main()
