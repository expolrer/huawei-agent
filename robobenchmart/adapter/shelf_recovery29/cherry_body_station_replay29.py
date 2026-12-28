"""Replay only the approved open-hand route and reobserve the can."""

import json

import numpy as np

from cherry_axial_pusher29 import slow_exact_polyline
from cherry_body_station_resume29 import verified_station_path
from close_refit import depth_points
from dataset_station import as_array, capture
from full_shelf_active_view import guarded_observe
from recovery import Rejected


def complete_receipt(report, prior_digest, nodes, start, count, hypotheses):
    indices = [x["index"] for x in report.get("checked_hypotheses", [])]
    if (report.get("status") != "recorded_station_geometry_checked"
            or report.get("source_receipt_sha256") != prior_digest
            or report.get("carried_prefix") != start or report.get("pose_hypotheses") != hypotheses
            or report.get("verified_hypotheses") != hypotheses or indices != list(range(start, hypotheses))
            or report.get("samples") != count or report.get("arm_commands") != 0
            or report.get("contact_commands") != 0 or not np.array_equal(report.get("nodes_rad"), nodes)):
        raise Rejected("recorded approach and contact were not fully validated on the same route")


def wrist_body_readback(filename, shelf_from_world, pose, target, model):
    with np.load(filename, allow_pickle=False) as data:
        points, _, camera = depth_points(data, "wrist", shelf_from_world, pixel_center=.5)
    axis, origin = pose[:3, 2], pose[:3, 3]
    axial = (points - origin) @ axis
    radial = np.linalg.norm(points - origin - axial[:, None] * axis, axis=1)
    residual = abs(radial - np.interp(axial, model.z, model.radius))
    section = (np.linalg.norm(points - target, axis=1) <= .025) & (axial >= .016) & (axial <= model.z[-1] - .016)
    support = section & (residual <= .004)
    measured = points[support]
    if len(measured) < 12:
        return dict(status="insufficient_body_depth", measured_points=len(measured))
    svals = np.linalg.svd(measured - measured.mean(axis=0), compute_uv=False) / np.sqrt(len(measured))
    p90 = float(np.quantile(residual[support], .9))
    can_confirm = p90 <= .0015 and svals[1] >= .002 and np.min(np.linalg.norm(measured - target, axis=1)) <= .010
    return dict(status="visible_body_consistent" if can_confirm else "body_depth_does_not_confirm_contact_patch",
                measured_points=len(measured), residual_p90_m=p90, second_spread_m=float(svals[1]),
                camera_shelf_m=camera[:3, 3].tolist(),
                nearest_measured_body_m=float(np.min(np.linalg.norm(measured - target, axis=1))))


def replay_station(hold, shelf, checker, pose, family, model, receipt, receipt_digest, verification, station_start, out,
                   *, probe_target=None, audit_probe=False, gap_extension=None, view_refit=None):
    joints = checker.b.agent.robot.get_active_joints()[4:]
    limits = np.stack([as_array(joints[i].get_limits())[0] for i in checker.indices])
    row, nodes, dense, done = verified_station_path(receipt, station_start[checker.indices], limits, len(family))
    complete_receipt(verification, receipt_digest, nodes, done, len(dense), len(family))
    arm = hold.joints_now()[4:11]
    if not np.allclose(arm, nodes[0], rtol=0., atol=1e-8):
        raise Rejected("simulation is not at the path's measured initial arm posture")
    path, timing = slow_exact_polyline(arm, dense, float(hold.env.control_timestep))
    filename = out / "cherry_body_station_wrist_rgbd.npz"
    original_hook = hold.env._after_simulation_step
    probe = {}
    new_view = {}
    extension = {}
    if probe_target is not None:
        from cherry_body_contact_trial29 import contact_cap, read_gap_evidence, screen_gap_extension
        from cherry_visual_retarget29 import translated_prefix

        last = station_start.copy()
        last[checker.indices] = nodes[-1]
        drive = checker.scene.plan_from_slot[:3, :3] @ np.asarray(row["drive"])
        saved = checker.start.copy()
        try:
            full_route = [last, *translated_prefix(checker, last, drive * .008, limits, .000075)]
            cap = contact_cap(verification)
            if gap_extension is not None:
                extension = read_gap_evidence(gap_extension)
                allowed_depth = .00065 + extension["physics_gap_m"] + extension["planning_overlap_m"]
                try:
                    extension.update(screen_gap_extension(checker, family,
                                                         full_route[:cap + extension["extra_ticks"] + 1],
                                                         allowed_depth))
                except Rejected as exc:
                    result = dict(status="gap_extension_screen_rejected", arm_commands=0, contacts=[])
                    return dict(status=result["status"], replay=result, contact_commands=0,
                                reason=str(exc), geometry_extension=extension)
            probe_route = np.asarray(full_route)[:cap + extension.get("extra_ticks", 0) + 1, checker.indices]
            dt = float(hold.env.control_timestep)
            speed_step = float(np.max(abs(np.diff(probe_route, axis=0))))
            if speed_step / dt > .9 or 2 * speed_step / dt**2 > 2.5:
                raise Rejected("short probe exceeds the original bounded joint dynamics")
        finally:
            checker.start = saved
            checker.place(pose, saved)

    def at_view(obs):
        capture(obs, filename, include_right_head=True)
        if view_refit is not None:
            from cherry_new_contact_view29 import collect_view

            body = wrist_body_readback(filename, np.linalg.inv(checker.frame), pose, np.asarray(row["aim"]), model)
            if body["status"] != "visible_body_consistent":
                new_view.update(status="new_view_requires_visible_target", readback=body, arm_commands=0)
                return
            new_view.update(collect_view(hold, shelf, checker, pose, family, view_refit, row["aim"], filename,
                                         out / "cherry_new_contact_wrist_rgbd.npz"))
            if new_view["status"] == "guarded_stop":
                raise Rejected("secondary observation stopped before return to the outer route")
        if probe_target is not None:
            from cherry_body_contact_trial29 import geometry_audit, run_probe

            probe.update(run_probe(hold, shelf, probe_target, checker.frame, pose, model, row["aim"],
                                   probe_route, verification, original_hook, out,
                                   audit=(lambda: geometry_audit(checker, probe_target, pose)) if audit_probe else None,
                                   extra_steps=extension.get("extra_ticks", 0)))

    obs, replay = guarded_observe(hold, hold.env, shelf, path, at_view=at_view)
    if probe_target is not None and not probe and (out / "body_probe_physical.json").exists():
        probe = json.loads((out / "body_probe_physical.json").read_text(encoding="utf-8"))
        probe.pop("substeps")
    result = dict(status=replay["status"], replay=replay, replay_commands=len(path),
                  timing=timing, contact_commands=probe.get("contact_commands", 0),
                  receipt_verified_hypotheses=len(family))
    if probe_target is not None:
        result["probe"] = probe
    if extension:
        result["geometry_extension"] = extension
    if view_refit is not None:
        result["additional_view"] = new_view
    if obs is not None:
        result["capture"] = filename.name
        result["target_readback"] = wrist_body_readback(filename, np.linalg.inv(checker.frame), pose,
                                                       np.asarray(row["aim"]), model)
    return result
