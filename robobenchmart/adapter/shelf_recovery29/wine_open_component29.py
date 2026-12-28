"""Replay one component of the short open-gripper motion that tipped the wine bottle."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from full_shelf_inward_support import probe_inward_roll
from full_shelf_recovery_probe import matrix
from full_shelf_supported_grasp import catalog_palm_anchor, fixed_payload_support_sweep, guarded_feedback_prefix, palm_hypotheses
from full_shelf_supported_pivot import test_pivot
from full_shelf_supported_wrist import adaptive_support_nodes, paced_support_spline, rotate_about_point
from full_shelf_visual_probe import run
from payload_geometry import visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck


def load_failed_prefix(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("open approach archive digest changed")
    trial, = json.loads(data)["trials"]
    active = trial["active_view"]
    feedback = active["open_feedback"]
    if (trial["case"] != "GenericRedWineBottle" or trial["impulse"] != "nudge"
            or active["status"] != "staged_feedback_prefix_guarded"
            or feedback.get("reason") != "RGB-D detected lateral tipping; no next prefix was commanded"):
        raise ValueError("expected the guarded staged wine-bottle approach")
    count = sum(row["motion"]["arm_commands"] for row in feedback["moves"])
    checked = active["support_grasp"]
    arm = np.asarray(checked["prefix_arm_path_rad"][:count], dtype=float)
    pose = np.asarray(checked["visual_pose_shelf"], dtype=float)
    if count != 12 or arm.shape != (12, 7) or pose.shape != (4, 4) or not np.isfinite(arm).all() or not np.isfinite(pose).all():
        raise ValueError("expected all twelve commands and the measured RGB-D pose")
    return arm, pose


def component_poses(start, measured_targets, contact):
    rotated, translated = [], []
    for target in measured_targets:
        anchored = rotate_about_point(start, contact, target[:3, :3] @ start[:3, :3].T)
        fixed_rotation = start.copy()
        fixed_rotation[:3, 3] += target[:3, 3] - anchored[:3, 3]
        rotated.append(anchored)
        translated.append(fixed_rotation)
    return np.asarray(rotated), np.asarray(translated)


def project_shelf_motion(start, poses, plan_from_shelf, component):
    basis = plan_from_shelf[:3, :3]
    movement = (poses[:, :3, 3] - start[:3, 3]) @ basis
    keep = {"lateral": (True, False, False), "sagittal": (False, True, True),
            "depth": (False, True, False), "height": (False, False, True)}.get(component)
    if keep is None:
        raise ValueError("unknown shelf translation component")
    movement[:, np.logical_not(keep)] = 0.
    projected = poses.copy()
    projected[:, :3, 3] = start[:3, 3] + movement @ basis.T
    return projected


def command_dynamics(start, path, dt):
    padded = np.vstack((start, start, path, path[-1]))
    speed = float(np.max(abs(np.diff(padded, axis=0))) / dt)
    acceleration = float(np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2)
    return dict(commands=len(path), velocity_rad_s=speed, acceleration_rad_s2=acceleration)


def bounded_speed(start, path, dt):
    measured = command_dynamics(start, path, dt)
    return measured["velocity_rad_s"] <= .088 + 1e-8 and measured["acceleration_rad_s2"] <= .248 + 1e-8


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, arm, reference, component,
          retimed):
    prefix = test_pivot(hold, shelf, target, before, settled, nominal, search, model, out, planner=planner,
                        execute=True, max_corrections=14, precise_righting=True)
    report = dict(status=prefix["status"], upright=prefix, component=component, closure_commands=0)
    if prefix["status"] != "visual_upright_candidate_requires_supported_release":
        return report
    lean = probe_inward_roll(hold, shelf, target, before, nominal, search, model, out,
                             fit=prefix["steps"][-1]["observation"]["catalog_pose"], planner=planner, result={},
                             roll_steps=9, deck_mesh=None, normal_rest=False)
    report["supported_inward_roll"] = lean
    if lean["status"] != "inward_roll_supported_only":
        return dict(report, status=lean["status"])
    fit = lean["inward_roll_steps"][-1]["observation"]["catalog_pose"]
    visual = visual_matrix(fit)
    shift = float(np.linalg.norm(visual[:3, 3] - reference[:3, 3]))
    angle = float(np.rad2deg(np.arccos(np.clip(visual[:3, 2] @ reference[:3, 2], -1., 1.))))
    report["start_pose_match"] = dict(delta_m=shift, delta_deg=angle)
    if shift > .0005 or angle > .3:
        return dict(report, status="component_start_different_from_archive")
    checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
    seed = checker.start.copy()
    joints = checker.indices

    def palm(q):
        fk = checker.pp.pinocchio_model
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    start = palm(seed)
    targets = []
    for command in arm:
        q = seed.copy()
        q[joints] = command
        targets.append(palm(q))
    try:
        pair, variants = palm_hypotheses(checker, visual)
        anchor = catalog_palm_anchor(checker, visual, pair)
        pitch, translation = component_poses(start, targets, anchor)
        plan_from_shelf = checker.scene.plan_from_slot
        total_translation = translation[-1, :3, 3] - start[:3, 3]
        report["stimulus"] = dict(anchored_rotation_deg=float(np.rad2deg(Rotation.from_matrix(
            pitch[-1, :3, :3] @ start[:3, :3].T).magnitude())), translation_plan_m=total_translation.tolist(),
            translation_shelf_m=(plan_from_shelf[:3, :3].T @ total_translation).tolist())
        target_poses = pitch if component == "rotation" else translation
        if component not in ("rotation", "translation"):
            target_poses = project_shelf_motion(start, target_poses, plan_from_shelf, component)
            report["stimulus"]["projected_translation_shelf_m"] = (plan_from_shelf[:3, :3].T @ (
                target_poses[-1, :3, 3] - start[:3, 3])).tolist()
        if retimed:
            target_poses = target_poses[2::3]
        outward = start[:3, 3] - (checker.scene.plan_from_slot @ visual)[:3, 3]
        outward /= np.linalg.norm(outward)
        mask = np.ones(len(seed), dtype=bool)
        mask[joints] = False
        nodes, report["keyframes"] = adaptive_support_nodes(checker, visual, seed, mask,
            lambda u: target_poses[round(u * len(target_poses)) - 1], outward, pair,
            fractions=np.arange(1, len(target_poses) + 1) / len(target_poses), exact_pose=True)
        if len(nodes) != len(target_poses):
            raise Rejected("isolated component does not keep the shallow palm contact without compensation")
        path = np.asarray(nodes)
        dt = float(hold.env.control_timestep)
        report["initial_command_dynamics"] = command_dynamics(seed[joints], path, dt)
        if not bounded_speed(seed[joints], path, dt):
            path = paced_support_spline(seed[joints], path, dt)
        report["retimed_command_dynamics"] = command_dynamics(seed[joints], path, dt)
        budget = 60 if retimed else 24
        if len(path) > budget or not bounded_speed(seed[joints], path, dt):
            raise Rejected("isolated component cannot run within the checked pace window")
        q_end = seed.copy()
        q_end[joints] = path[-1]
        endpoint = palm(q_end)
        desired = target_poses[-1]
        delta = float(np.linalg.norm(endpoint[:3, 3] - desired[:3, 3]))
        theta = float(np.rad2deg(Rotation.from_matrix(endpoint[:3, :3] @ desired[:3, :3].T).magnitude()))
        report["component_endpoint_error"] = dict(translation_m=delta, rotation_deg=theta)
        if delta > .00008 or theta > .06:
            raise Rejected("inverse endpoint error is too large relative to the diagnostic motion")
        report["approach_path_rad"] = path.tolist()
        report["geometry"] = fixed_payload_support_sweep(checker, pair, variants, path)
    except Rejected as exc:
        return dict(report, status="component_geometry_rejected", reason=str(exc))
    feedback = guarded_feedback_prefix(hold, shelf, target, before, nominal, search, model, out,
                                       planner=planner, fit=fit, path=path, command_budget=budget)
    return dict(report, status=feedback["status"], feedback=feedback)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "aligned-stations", "planner", "geometry-source", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--geometry-sha256", required=True)
    p.add_argument("--component", choices=("rotation", "translation", "sagittal", "lateral", "depth", "height"), required=True)
    p.add_argument("--retimed", action="store_true")
    a = p.parse_args()
    root, stations = a.root.resolve(strict=True), a.aligned_stations.resolve(strict=True)
    digest = hashlib.sha256(stations.read_bytes()).hexdigest()
    if digest != "4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9":
        p.error("expected the independently verified 29 alignment receipt")
    arm, reference = load_failed_prefix(a.geometry_source, a.geometry_sha256)
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(probe, planner=a.planner.resolve(strict=True), arm=arm, reference=reference, component=a.component,
                     retimed=a.retimed),
        published_shelf=root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work",
        aligned_stations=(stations, digest))
