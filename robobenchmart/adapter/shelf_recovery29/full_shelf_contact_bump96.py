"""Inject a short shoulder-height contact impulse without teleporting stock."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from full_shelf_visual_probe import IMPULSES, run


PROFILES = {
    "cola_light": ("cola", .040),
    "cola_mid": ("cola", .095),
    "cherry_light": ("CherrySodaCan", .075),
    "cherry_mid": ("CherrySodaCan", .145),
    "cola_pivot_threshold": ("cola", None),
    "cola_outer_edge": ("cola", None),
    "cherry_pivot_threshold": ("CherrySodaCan", None),
}
OUTER_EDGE_DIRECTION = (-1., .10)


def pivot_speed_budget(height, radius):
    middle = .5 * height
    inertia_per_mass = .25 * radius**2 + height**2 / 12. + radius**2 + middle**2
    barrier_per_mass = 9.81 * (np.hypot(radius, middle) - middle)
    return float(1.10 * np.sqrt(2. * inertia_per_mass * barrier_per_mass) / (.84 * height))


def bump(rigid, frame, nominal, tick, *, speed_budget, horizontal_direction=(1., .18)):
    calibrated = speed_budget is None
    pulses = 1 if calibrated else 3
    if not 1 <= tick <= pulses:
        return None
    mass = rigid.get_mass()
    if not np.isfinite(mass) or mass <= 0.:
        raise ValueError("contact stimulus requires a dynamic package with finite mass")
    bounds = nominal + np.array([[.004, .004, .004], [-.004, -.004, -.004]])
    point = np.mean(bounds, axis=0)
    direction = np.r_[horizontal_direction, 0.]
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-6:
        raise ValueError("invalid horizontal disturbance direction")
    point[0] = bounds[int(direction[0] < 0.), 0]
    height = bounds[1, 2] - bounds[0, 2]
    point[2] = bounds[0, 2] + .84 * height
    radius = .5 * (bounds[1, 0] - bounds[0, 0])
    if not .05 <= height <= .45 or not .01 <= radius <= .10:
        raise ValueError("contact stimulus requires a supported round package size")
    if calibrated:
        speed_budget = pivot_speed_budget(height, radius)
    impulse = mass * speed_budget / pulses * direction / np.linalg.norm(direction)
    world_force = frame[:3, :3] @ impulse
    world_contact = frame[:3, :3] @ point + frame[:3, 3]
    rigid.add_force_at_point(world_force.astype(np.float32), world_contact.astype(np.float32), mode="impulse")
    return dict(tick=tick, application_point_shelf_m=point.tolist(), impulse_shelf_ns=impulse.tolist(),
                equivalent_speed_budget_m_s=speed_budget, ideal_cylinder_calibration=calibrated)


def detect_grasp_target(before, after, nominal, search, model, *, connected_depth_refit=False,
                        extend_lateral_refit=False, dense_front_refit=False):
    from full_shelf_visual_probe import detect, fixed_view_pairs

    change, selected, points = detect(before, after, nominal, search, model)
    if connected_depth_refit and change["status"] == "candidate_observed" and "catalog_pose" not in change:
        from depth_target_component import extend_lateral_bounds, refit

        original_views, current_views, _ = fixed_view_pairs(before, after)
        bounds = extend_lateral_bounds(search, points, model.z[-1]) if extend_lateral_refit else search
        evidence, pixels, expanded = refit(original_views, current_views, bounds, nominal[0, 2] + .004,
                                          selected, model)
        change["connected_depth_refit"] = evidence
        if dense_front_refit and "catalog_pose" not in evidence:
            front_lane = np.asarray(search, dtype=float).copy()
            front_lane[1, 1] = min(front_lane[1, 1], nominal[1, 1] - .004)
            evidence, pixels, expanded = refit(original_views, current_views, front_lane, nominal[0, 2] + .004,
                                              selected, model, include_unchanged=True)
            change["dense_front_refit"] = evidence
        if "catalog_pose" in evidence:
            change["catalog_pose"] = evidence["catalog_pose"]
            selected, points = pixels, expanded
    return change, selected, points


def dry_grasp(hold, shelf, target, before, settled, nominal, search, model, out, *, planner,
              approach_mode="body", recenter=False, deck_mesh=None, reverse_return=False,
              free_return_yaw=False, connected_depth_refit=False, extend_lateral_refit=False, approach_hint=None,
              axis_depth_extent=False, lateral_recenter=False, raise_during_withdrawal=False,
              left_post_clearance_m=None, search_retreat_corridor=False, staged_insertion=False,
              jaw_sweep_step_m=None, shelf_cell_root=None, long_staging=False, far_staging=False,
              dense_front_refit=False, aisle_lateral_offset_m=0., return_forward_offset_m=0.):
    from dataset_station import as_array
    from full_shelf_recovery_probe import matrix
    from full_shelf_supported_transfer import screen_grasps
    from full_shelf_visual_probe import score_pixels, sensor_views

    after = sensor_views(settled, np.linalg.inv(matrix(shelf)))
    change, pixels, points = detect_grasp_target(before, after, nominal, search, model,
                                                 connected_depth_refit=connected_depth_refit,
                                                 extend_lateral_refit=extend_lateral_refit,
                                                 dense_front_refit=dense_front_refit)
    if "connected_depth_refit" in change:
        evidence = change["connected_depth_refit"]
        if "catalog_pose" in evidence:
            actor = int(as_array(target.per_scene_id).reshape(-1)[0])
            evidence["simulator_pixel_audit"] = score_pixels(settled, pixels, actor)
        (out / "connected_depth_refit.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    fit = change.get("catalog_pose")
    if fit is None or points is None:
        return dict(status="no_verified_grasp_pose", observation=change, arm_commands=0, closure_commands=0)
    aisle_front = None
    if deck_mesh is not None:
        from full_shelf_supported_departure import front_support_margin

        aisle_front = front_support_margin(deck_mesh, nominal[0, 2] + .004, fit)["deck_front_y_m"]
    shelf_constraint = {}
    if shelf_cell_root is not None:
        from shelf_arm_frames import cell_from_verified_shelf

        shelf_constraint["shelf_cell"] = cell_from_verified_shelf(shelf_cell_root, nominal)
    screen = screen_grasps(hold, shelf, target, fit, points, nominal, model, planner, check_approach=True,
                           diagnose=approach_mode != "body", approach_mode=approach_mode, recenter=recenter,
                           aisle_front_y=aisle_front, reverse_return=reverse_return,
                           free_return_yaw=free_return_yaw, approach_hint=approach_hint,
                           axis_depth_extent=axis_depth_extent, lateral_recenter=lateral_recenter,
                           raise_during_withdrawal=raise_during_withdrawal,
                           left_post_clearance_m=left_post_clearance_m,
                           search_retreat_corridor=search_retreat_corridor, staged_insertion=staged_insertion,
                           jaw_sweep_step_m=jaw_sweep_step_m, long_staging=long_staging, far_staging=far_staging,
                           aisle_lateral_offset_m=aisle_lateral_offset_m,
                           return_forward_offset_m=return_forward_offset_m,
                           **shelf_constraint)
    return dict(status=screen["status"], observation=change, grasp_screen=screen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--aligned-stations", type=Path, required=True)
    p.add_argument("--profile", required=True, choices=PROFILES)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--grasp-screen", action="store_true")
    p.add_argument("--upper-entry", action="store_true")
    p.add_argument("--recenter-jaw", action="store_true")
    p.add_argument("--pad-depth", action="store_true")
    p.add_argument("--deep-pad", action="store_true")
    p.add_argument("--aisle-righting", action="store_true")
    p.add_argument("--reverse-return", action="store_true")
    p.add_argument("--free-return-yaw", action="store_true")
    p.add_argument("--connected-depth-refit", action="store_true")
    p.add_argument("--extend-lateral-refit", action="store_true")
    p.add_argument("--alternate-cola-entry", action="store_true")
    p.add_argument("--alternate-cherry-entry", action="store_true")
    p.add_argument("--axis-depth-extent", action="store_true")
    p.add_argument("--lateral-recenter", action="store_true")
    p.add_argument("--raise-during-withdrawal", action="store_true")
    p.add_argument("--left-post-clearance-m", type=float)
    p.add_argument("--search-retreat-corridor", action="store_true")
    p.add_argument("--staged-insertion", action="store_true")
    p.add_argument("--diagnostic-half-timestep", action="store_true")
    p.add_argument("--shelf-joint-constraints", action="store_true")
    p.add_argument("--outer-checked-side", action="store_true")
    p.add_argument("--outer-long-staging", action="store_true")
    p.add_argument("--outer-far-staging", action="store_true")
    a = p.parse_args()
    if a.reverse_return and not (a.aisle_righting and a.grasp_screen):
        p.error("reverse return requires the grasp screen and aisle righting")
    if a.free_return_yaw and not a.reverse_return:
        p.error("return yaw variants require reverse return")
    if a.deep_pad and not (a.grasp_screen and a.pad_depth and a.profile == "cherry_pivot_threshold"):
        p.error("the deeper-pad comparison uses the frozen cherry-can disturbance")
    if a.connected_depth_refit and not a.grasp_screen:
        p.error("connected depth refit requires the grasp screen")
    if a.extend_lateral_refit and not a.connected_depth_refit:
        p.error("lateral crop refit requires connected depth")
    if a.alternate_cola_entry and not (a.grasp_screen and a.pad_depth and a.profile == "cola_pivot_threshold"):
        p.error("alternate cola entry requires the original cola disturbance and pad-depth screen")
    if a.alternate_cherry_entry and not (a.deep_pad and a.profile == "cherry_pivot_threshold"):
        p.error("alternate cherry entry requires the original can disturbance and deep-pad screen")
    if a.axis_depth_extent and not (a.grasp_screen and a.aisle_righting):
        p.error("axis depth extent only applies to a staged aisle righting check")
    if a.lateral_recenter and not (a.axis_depth_extent and a.profile == "cola_outer_edge"):
        p.error("lateral recenter requires the outer-edge axis-envelope comparison")
    if a.raise_during_withdrawal and not a.lateral_recenter:
        p.error("early lift comparison requires recentering the outer-edge payload first")
    if a.left_post_clearance_m is not None and not (a.raise_during_withdrawal
            and -1.21 <= a.left_post_clearance_m <= -1.18):
        p.error("left-post comparison requires the reviewed inner edge and diagonal withdrawal")
    if a.search_retreat_corridor and a.left_post_clearance_m is None:
        p.error("retreat corridor requires the measured left-post clearance")
    if a.staged_insertion and not (a.grasp_screen and a.profile == "cola_outer_edge"):
        p.error("staged insertion comparison requires the outer-edge cola screen")
    if a.diagnostic_half_timestep and not (a.grasp_screen and a.profile == "cola_outer_edge"):
        p.error("refined timestep recipes are only used for the diagnostic outer-edge comparison")
    if a.shelf_joint_constraints and not a.grasp_screen:
        p.error("per-joint shelf constraints require the geometry screen")
    if a.outer_checked_side and not (a.grasp_screen and a.pad_depth and a.profile == "cola_outer_edge"):
        p.error("checked grasp side requires the saved outer-edge cola protocol")
    if a.outer_long_staging and not (a.outer_checked_side and a.staged_insertion and a.shelf_joint_constraints):
        p.error("long staging requires the checked cola side, staged insertion, and per-joint constraints")
    if a.outer_far_staging and not a.outer_long_staging:
        p.error("far staging requires the guarded alternate outer-edge entry")
    root = a.root.resolve(strict=True)
    stations = a.aligned_stations.resolve(strict=True)
    archived = root / "audits/recovery_v02/full_shelf_aligned_36.ldGv2BjX/work/aligned_stations.json"
    if not stations.is_relative_to(root / "runs_96") and stations != archived:
        p.error("measured alignment receipt for this host is required")
    case, speed = PROFILES[a.profile]
    direction = OUTER_EDGE_DIRECTION if a.profile == "cola_outer_edge" else (1., .18)
    IMPULSES[a.profile] = 0., 0.
    scan = None
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    if a.grasp_screen:
        planner = root / "recovery_full_shelf.Je35cnRJ/frozen_fixture/frame_consistent_planner.py"
        mode = "deep_pad" if a.deep_pad else ("pad_depth" if a.pad_depth else ("upper" if a.upper_entry else "body"))
        mesh = (root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work/scene/shelf_metal_lateral_gap2.glb"
                if a.aisle_righting else None)
        hint = ((-.019, 1.) if a.outer_checked_side else (-.019, -1.) if a.alternate_cola_entry else
                (0., -1.) if a.alternate_cherry_entry else None)
        scan = partial(dry_grasp, planner=planner, approach_mode=mode,
                       recenter=a.recenter_jaw, deck_mesh=mesh, reverse_return=a.reverse_return,
                       free_return_yaw=a.free_return_yaw, connected_depth_refit=a.connected_depth_refit,
                       extend_lateral_refit=a.extend_lateral_refit,
                       approach_hint=hint,
                       axis_depth_extent=a.axis_depth_extent, lateral_recenter=a.lateral_recenter,
                       raise_during_withdrawal=a.raise_during_withdrawal,
                       left_post_clearance_m=a.left_post_clearance_m,
                       search_retreat_corridor=a.search_retreat_corridor, staged_insertion=a.staged_insertion,
                       shelf_cell_root=shelf if a.shelf_joint_constraints else None,
                       long_staging=a.outer_long_staging, far_staging=a.outer_far_staging)
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", case, True, selected_impulse=a.profile, scan=scan,
        published_shelf=shelf,
        aligned_stations=(stations, hashlib.sha256(stations.read_bytes()).hexdigest()),
        disturbance=partial(bump, speed_budget=speed, horizontal_direction=direction),
        sim_config={"sim_freq": 200, "control_freq": 20} if a.diagnostic_half_timestep else None)
