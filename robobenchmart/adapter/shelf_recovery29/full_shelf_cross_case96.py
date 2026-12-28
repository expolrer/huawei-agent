"""Observe standardized disturbances and optionally screen cross-SKU recovery on 96."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from full_shelf_visual_probe import IMPULSES, run
from full_shelf_contact_bump96 import bump, dry_grasp


PROFILES = {
    "cola_low": ("cola", -.050, 3.45),
    "cola_high": ("cola", -.066, 4.30),
    "cherry_low": ("CherrySodaCan", -.090, 7.50),
    "cherry_high": ("CherrySodaCan", -.110, 9.00),
    "lit_inboard": ("lit", .035, -2.50),
    "lit_lateral": ("lit", .045, 4.30),
    "lit_side_pivot": ("lit", 0., 0.),
    "lit_diagonal_pivot": ("lit", 0., 0.),
    "lit_shoulder_bump": ("lit", 0., 0.),
}


def lateral_disturbance(rigid, frame, _nominal, tick, *, speed, roll):
    if tick != 1:
        return None
    rigid.linear_velocity = (frame[:3, :3] @ [speed, 0., 0.]).astype(np.float32)
    rigid.angular_velocity = (frame[:3, :3] @ [0., roll, 0.]).astype(np.float32)
    return dict(tick=tick, shelf_x_velocity_m_s=speed, rotation_about_shelf_y_rad_s=roll)


def side_pivot_disturbance(rigid, frame, nominal, tick, *, heading_deg=0.):
    if tick != 1:
        return None
    width, _, height = np.asarray(nominal)[1] - np.asarray(nominal)[0] - .008
    radius = .5 * width
    if not .025 <= radius <= .048 or not .14 <= height <= .20:
        raise ValueError("side pivot requires the reviewed tall can dimensions")
    if not 0. <= heading_deg <= 45.:
        raise ValueError("side pivot heading must point along or inward of the shelf front")
    lift = np.hypot(radius, height / 2.) - height / 2.
    inertia_per_mass = height**2 / 3. + 1.25 * radius**2
    omega = 1.18 * np.sqrt(2. * 9.81 * lift / inertia_per_mass)
    heading = np.deg2rad(heading_deg)
    direction = np.array([np.cos(heading), np.sin(heading), 0.])
    up = np.array([0., 0., 1.])
    angular = omega * np.cross(up, direction)
    linear = np.cross(angular, height / 2. * up - radius * direction)
    rigid.linear_velocity = (frame[:3, :3] @ linear).astype(np.float32)
    rigid.angular_velocity = (frame[:3, :3] @ angular).astype(np.float32)
    return dict(tick=tick, pivot_radius_m=radius, heading_deg=heading_deg,
                shelf_velocity_m_s=linear.tolist(), shelf_angular_rad_s=angular.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--aligned-stations", type=Path, required=True)
    p.add_argument("--case", required=True, choices=("cola", "CherrySodaCan", "lit"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=PROFILES)
    p.add_argument("--grasp-screen", action="store_true")
    p.add_argument("--upper-entry", action="store_true")
    p.add_argument("--refine-upper-depth", action="store_true")
    p.add_argument("--upper-pad-bracket", action="store_true")
    p.add_argument("--upper-wrist-roll", action="store_true")
    p.add_argument("--fine-jaws", action="store_true")
    p.add_argument("--fine-center", action="store_true")
    p.add_argument("--alternate-axial-band", action="store_true")
    p.add_argument("--deeper-pad", action="store_true")
    p.add_argument("--shift-entry", action="store_true")
    p.add_argument("--closure-axis-tilt", action="store_true")
    p.add_argument("--optical-insertion", action="store_true")
    p.add_argument("--fine-optical-insertion", action="store_true")
    p.add_argument("--shelf-joint-constraints", action="store_true")
    a = p.parse_args()
    if a.upper_entry and (a.case != "lit" or not a.grasp_screen):
        p.error("the upper-entry comparison requires the Lit geometry screen")
    if a.refine_upper_depth and not a.upper_entry:
        p.error("depth refinement requires the established upper-entry comparison")
    if a.upper_pad_bracket and not a.refine_upper_depth:
        p.error("pad bracket requires the reviewed upper-entry depth screen")
    if a.upper_wrist_roll and (not a.refine_upper_depth or a.upper_pad_bracket):
        p.error("wrist roll is a separate comparison against the established upper-entry depth screen")
    if a.fine_jaws and not a.upper_wrist_roll:
        p.error("fine jaw sampling requires the established Lit wrist-roll poses")
    if a.fine_center and not a.fine_jaws:
        p.error("fine centering is a dry comparison using the same fine jaw sampling")
    if a.alternate_axial_band and not a.fine_center:
        p.error("alternate axial band requires the same fine-jaw and fine-center baseline")
    if a.deeper_pad and (not a.fine_center or a.alternate_axial_band):
        p.error("deeper-pad comparison requires the established fine-center wrist rolls on the original side")
    if a.shift_entry and (not a.fine_center or a.alternate_axial_band or a.deeper_pad):
        p.error("entry-direction comparison uses only the two reviewed deeper insertions on the original band")
    if a.closure_axis_tilt and (not a.fine_center or a.alternate_axial_band or a.deeper_pad or a.shift_entry):
        p.error("closure-axis tilt is a separate comparison on the reviewed original band")
    if a.optical_insertion and not a.closure_axis_tilt:
        p.error("optical insertion requires the reviewed closure-axis tilt baseline")
    if a.fine_optical_insertion and (not a.closure_axis_tilt or a.optical_insertion or not a.shelf_joint_constraints):
        p.error("fine optical insertion requires the same reachable tilt and per-joint shelf checks")
    if a.shelf_joint_constraints and not a.grasp_screen:
        p.error("per-joint shelf constraints require the geometry screen")
    root = a.root.resolve(strict=True)
    stations = a.aligned_stations.resolve(strict=True)
    if not stations.is_relative_to(root / "runs_96"):
        p.error("an alignment receipt measured in this installation is required")
    disturbance = None
    if a.profile is not None:
        case, speed, roll = PROFILES[a.profile]
        if case != a.case:
            p.error("disturbance profile is for a different SKU")
        IMPULSES[a.profile] = speed, roll
        if a.profile == "lit_lateral":
            disturbance = partial(lateral_disturbance, speed=speed, roll=roll)
        if a.profile == "lit_side_pivot":
            disturbance = side_pivot_disturbance
        if a.profile == "lit_diagonal_pivot":
            disturbance = partial(side_pivot_disturbance, heading_deg=35.)
        if a.profile == "lit_shoulder_bump":
            disturbance = partial(bump, speed_budget=None, horizontal_direction=(1., .27))
    digest = hashlib.sha256(stations.read_bytes()).hexdigest()
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    catalog_mesh = None
    if a.case == "lit":
        catalog_mesh = (root / "shelf_recovery_assets_v01/RoboBenchMart/assets/preprocessed"
                        / "lit_energy_-_energy_drink_by_mikhail_litvin_rotated.glb")
        if hashlib.sha256(catalog_mesh.read_bytes()).hexdigest() != "e8b1cad4fc341242768a99d55869a248e38252251414375bd1a650693c01154a":
            p.error("Lit visual CAD does not match the frozen shelf asset")
    scan = None
    if a.grasp_screen:
        mode = "upper_refined" if a.refine_upper_depth else ("upper" if a.upper_entry else "deep_pad")
        approach_mode = "upper_pad_bracket" if a.upper_pad_bracket else mode
        if a.upper_wrist_roll:
            approach_mode = "upper_wrist_roll_fine_center" if a.fine_center else "upper_wrist_roll"
        if a.alternate_axial_band:
            approach_mode = "upper_wrist_roll_alternate_band"
        if a.deeper_pad:
            approach_mode = "upper_wrist_roll_deeper_pad"
        if a.shift_entry:
            approach_mode = "upper_wrist_roll_shift_entry"
        if a.closure_axis_tilt:
            approach_mode = "upper_closure_axis_tilt"
        if a.optical_insertion:
            approach_mode = "upper_optical_insertion"
        if a.fine_optical_insertion:
            approach_mode = "upper_optical_insertion_fine"
        scan = partial(dry_grasp, planner=root / "recovery_full_shelf.Je35cnRJ/frozen_fixture/frame_consistent_planner.py",
                       approach_mode=approach_mode, recenter=True,
                       connected_depth_refit=True, extend_lateral_refit=True,
                       deck_mesh=shelf / "scene/shelf_metal_lateral_gap2.glb", free_return_yaw=True,
                       staged_insertion=a.upper_entry, raise_during_withdrawal=a.upper_entry,
                       jaw_sweep_step_m=.00015 if a.fine_jaws else None,
                       **({"shelf_cell_root": shelf} if a.shelf_joint_constraints else {}))
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", a.case, True,
        selected_impulse=a.profile, published_shelf=shelf, aligned_stations=(stations, digest),
        scan=scan, catalog_mesh=catalog_mesh, disturbance=disturbance)
    if a.profile is not None:
        if a.profile in ("lit_side_pivot", "lit_diagonal_pivot"):
            axes = dict(recorded_in="imposed_disturbance", method="calibrated bottom-edge pivot velocity")
        elif a.profile == "lit_shoulder_bump":
            axes = dict(recorded_in="imposed_disturbance", method="calibrated horizontal shoulder impulse")
        elif a.profile == "lit_lateral":
            axes = dict(shelf_x_velocity_m_s=speed, rotation_about_shelf_y_rad_s=roll)
        else:
            axes = dict(shelf_y_velocity_m_s=speed, tumble_x_rad_s=roll)
        (a.out / "disturbance_parameters.json").write_text(json.dumps(dict(
            case=case, profile=a.profile, **axes), indent=2) + "\n")
