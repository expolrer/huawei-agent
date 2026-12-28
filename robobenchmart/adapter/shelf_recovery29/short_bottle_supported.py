"""Evaluate deck-supported righting without relying on an airborne grasp."""

import numpy as np
from scipy.spatial.transform import Rotation

from cola_supported_pivot import check_payload_path, collision_support_points, righting_path
from recovery import Rejected
from screen_supported_roll_arm96 import check_support_envelope, roll_arm_path
from shelf_arm_frames import require_arm_frames


def verified_flat_deck_witness(mesh, cell):
    import trimesh

    triangles = mesh.triangles
    lower, upper = triangles.min(axis=1), triangles.max(axis=1)
    normal = mesh.face_normals
    cap = .0004
    proven = []

    def witness(hit):
        p = np.asarray(hit["point_shelf_m"], dtype=float)
        if ("mixed_shelf" not in hit["obstacle"] or not np.isfinite(p).all()
                or not 0. < hit["depth_m"] <= cap or abs(p[2] - cell.floor) > cap
                or not cell.x_min + .002 <= p[0] <= cell.x_max - .002
                or not cell.front + .002 <= p[1] <= cell.back - .002):
            return False
        near = np.all((lower <= p + cap) & (upper >= p - cap), axis=1)
        if not near.any():
            return False
        local = triangles[near]
        closest = trimesh.triangles.closest_point(local, np.broadcast_to(p, (len(local), 3)).copy())
        touched = np.linalg.norm(closest - p, axis=1) <= cap
        if not touched.any():
            return False
        planes = local[touched]
        if (np.any(abs(normal[near][touched, 2]) < .99)
                or np.any(abs(planes[:, :, 2] - cell.floor) > cap)):
            return False
        proven.append(dict(point_shelf_m=p.tolist(), depth_m=hit["depth_m"], source_normal=hit["normal_shelf"]))
        return True

    return witness, proven


def near_upright_depth_window(checker, package, path, surface, catalog, limits, failure, witness):
    series = []
    for index in sorted({failure, len(path) - 1}):
        row = dict(index=index, nominal_base_shelf_m=path[index, :3, 3].tolist(), candidates=[])
        series.append(row)
        for millimeters in range(9):
            shifted = path[index].copy()
            shifted[1, 3] += .001 * millimeters
            audit = {}
            ok = check_payload_path(checker, package, [shifted], surface, limits, audit,
                                    independently_check=catalog, deck_faces_only=True,
                                    flat_mesh_witness=witness, deck_plane_uncertainty=True)
            row["candidates"].append(dict(inboard_shift_mm=millimeters, passed=ok, reason=audit.get("reason")))
    return series


def join_standing_endpoint(path, target, forward_m, fraction, start_deg, inset_m=0.):
    path = path.copy()
    tilt = np.rad2deg(np.arccos(np.clip(path[:, 2, 2], -1., 1.)))
    phases = np.linspace(0., 1., len(path))

    def smooth(t):
        t = np.clip(t, 0., 1.)
        return t**3 * (10. - 15. * t + 6. * t**2)

    original_end = path[-1].copy()
    if (np.linalg.norm(target[:2, 3] - original_end[:2, 3]) > .04
            or abs(target[2, 3] - original_end[2, 3]) > .0005
            or Rotation.from_matrix(target[:3, :3].T @ original_end[:3, :3]).magnitude() > np.deg2rad(.05)):
        raise Rejected("standing endpoint differs from the measured rolling family")
    path[:, 0, 3] += fraction * smooth(phases) * (target[0, 3] - original_end[0, 3])
    path[:, 1, 3] += smooth(3. * phases) * (target[1, 3] + .003 - forward_m - original_end[1, 3])
    blend = smooth((start_deg - tilt) / start_deg)[:, None]
    path[:, :2, 3] += blend * (target[:2, 3] - path[-1, :2, 3])
    path[:, 1, 3] += inset_m * smooth((8. - tilt) / 3.) * smooth(tilt / 2.)
    return path


def screen_standing_join(checker, package, closed, model, cell, *, deck_mesh, asset, candidate):
    import trimesh
    from scipy.spatial import ConvexHull
    from short_bottle_placement import audit_clipped_support, clipped_support_margin

    physical = collision_support_points(checker.scene)
    catalog = model.support_points(144)
    limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    body = trimesh.load(asset, force="scene").to_mesh()
    body.apply_translation([0., 0., -body.bounds[0][2]])
    hull = trimesh.Trimesh(vertices=physical, faces=ConvexHull(physical).simplices, process=False)
    deck = trimesh.load(deck_mesh, force="scene").to_mesh()
    witness, _ = verified_flat_deck_witness(deck, cell)
    gravity = np.c_[np.zeros((5, 2)), np.linspace(.28, .60, 5) * model.z[-1]]
    target = np.asarray(candidate["pose_shelf"], dtype=float)
    endpoint = audit_clipped_support(checker, target, cell, (hull, body), gravity, witness)
    result = dict(status="verified_endpoint_join_screen_incomplete", endpoint=endpoint, commands=0, trials=[],
                  fixture_sha256=candidate["fixture_sha256"])
    if not endpoint["qualified"]:
        return dict(result, status="verified_endpoint_clearance_changed")
    original = righting_path(package, physical, cell.floor)
    for outward, fraction, switch, inset in ((.002, 1., 8., .0015), (.002, 1., 8., .0025), (.002, 1., 8., .0035),
                                              (.002, 1., 8., 0.), (.002, .5, 8., 0.), (.002, 0., 8., 0.),
                                              (.003, 1., 8., 0.), (.002, 1., 4., 0.), (.002, 1., 14., 0.)):
        path = join_standing_endpoint(original, target, outward, fraction, switch, inset_m=inset)
        trial = dict(outward_m=outward, centering_fraction=fraction, transition_deg=switch, terminal_inset_m=inset,
                     planned_waypoints=len(path), clipped_assessments=0)
        result["trials"].append(trial)

        def support(pose, points):
            try:
                return check_support_envelope(pose, points, limits)
            except Rejected as exc:
                if pose[2, 2] < np.cos(np.deg2rad(4.)) or "deck margin" not in str(exc):
                    raise
            value = clipped_support_margin(hull if points is physical else body, pose, cell, gravity)
            trial["clipped_assessments"] += 1
            return value["min_center_margin_m"]

        payload_clear = check_payload_path(checker, package, path, physical, limits, trial,
                                           independently_check=catalog, take_witness=True, deck_faces_only=True,
                                           flat_mesh_witness=witness, deck_plane_uncertainty=True, support_check=support)
        trial["min_clearance_or_com_m"] = trial.pop("min_support_to_edge_m", None)
        if not payload_clear:
            blocked = path[trial["blocked_pose"]]
            trial["blocked_tilt_deg"] = float(np.rad2deg(np.arccos(np.clip(blocked[2, 2], -1., 1.))))
            trial["blocked_xy_mm_from_landing"] = ((blocked[:2, 3] - target[:2, 3]) * 1000.).tolist()
            continue
        trial["payload_clear"] = True
        result["status"] = "verified_endpoint_payload_geometry_checked"
        sampled = path[np.unique(np.r_[np.arange(0, len(path), 2), len(path) - 1])]
        try:
            arm = trial["arm"] = roll_arm_path(checker, package, sampled, closed, physical, limits, transport=True,
                                               samples_per_segment=2, local_ik=True)
            if arm["status"] == "roll_arm_geometry_checked":
                joints = np.asarray(arm["arm_path_rad"], dtype=float)
                require_arm_frames(checker, joints[0], joints[1:], trial)
                return dict(result, status="verified_endpoint_arm_geometry_checked")
        except Rejected as exc:
            trial["arm_rejection"] = str(exc)
    return result


def screen_supported_turn(checker, package, closed, model, cell, nominal, *, deck_mesh, forward_offset_m=0.):
    import trimesh

    reference = np.asarray(nominal)[:, :2].mean(axis=0)
    limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    catalog = model.support_points(144)
    physical = collision_support_points(checker.scene)
    record = dict(status="supported_roll_screen_incomplete", commands=0, trials=[])
    if np.max(abs(np.array([physical.min(axis=0), physical.max(axis=0)])
                  - np.array([catalog.min(axis=0), catalog.max(axis=0)]))) > .012:
        return dict(record, reason="collision hull bounds do not align with the measured catalog")
    roll = righting_path(package, physical, cell.floor)
    mesh = trimesh.load(deck_mesh, force="scene").to_mesh()
    # The terminal slide is distributed through the turn and separately checked against stock.
    error = roll[-1, :2, 3] - reference
    phases = np.linspace(0., 1., len(roll))
    blend = phases**3 * (10. - 15. * phases + 6. * phases**2)
    lead_phase = np.clip(3. * phases, 0., 1.)
    lead = lead_phase**3 * (10. - 15. * lead_phase + 6. * lead_phase**2)
    for fraction in (0., .5, 1.):
        path = roll.copy()
        path[:, :2, 3] -= blend[:, None] * (error * fraction)
        if forward_offset_m:
            path[:, 1, 3] -= lead * (error[1] * (1. - fraction) + forward_offset_m)
        trial = dict(centering_fraction=fraction, nominal_terminal_offset_m=(path[-1, :2, 3] - reference).tolist(),
                     payload_hypotheses_checked=0, planned_waypoints=len(roll))
        record["trials"].append(trial)
        witness, proven = verified_flat_deck_witness(mesh, cell)
        trial["payload_clear"] = check_payload_path(checker, package, path, physical, limits, trial,
                                                   independently_check=catalog, take_witness=True, deck_faces_only=True,
                                                   flat_mesh_witness=witness, deck_plane_uncertainty=True)
        trial.update(flat_mesh_witnesses=len(proven), first_flat_mesh_witness=proven[0] if proven else None)
        if not trial["payload_clear"]:
            if forward_offset_m and trial["blocked_pose"] >= .9 * len(path):
                trial["near_upright_depth_window"] = near_upright_depth_window(
                    checker, package, path, physical, catalog, limits, trial["blocked_pose"], witness)
            continue
        sampled = path[np.unique(np.r_[np.arange(0, len(path), 2), len(path) - 1])]
        try:
            arm = roll_arm_path(checker, package, sampled, closed, physical, limits, transport=True,
                                samples_per_segment=2, local_ik=True)
            trial["arm"] = arm
            if arm["status"] == "roll_arm_geometry_checked":
                q = np.asarray(arm["arm_path_rad"], dtype=float)
                require_arm_frames(checker, q[0], q[1:], trial)
                trial["terminal_pose_shelf"] = path[-1].tolist()
                record["status"] = "supported_roll_full_arm_geometry_checked"
                break
        except Rejected as exc:
            trial["arm_rejection"] = str(exc)
    return record


def acquire_held_depth(guard, shelf, target, before, nominal, search, model, out, *, package, held_grip, report,
                       planner, after_motion=False, truth_log=None, offset_log=None):
    from cherry_head_acquisition import sample_head_views
    from full_shelf_recovery_probe import matrix
    from full_shelf_temporal_track import confirm_projected_depth
    from full_shelf_visual_probe import points_and_pixels

    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    result = report["supported_hold_views"] = {}
    arm = guard.hold.joints_now()[4:11].copy()
    try:
        sample_head_views(guard, frame, planner, package, arm, held_grip, out, "held", result,
                          goals=((-.16, .11), (.16, .11)), after_motion=after_motion, truth_log=truth_log,
                          offset_log=offset_log)
    except Rejected as exc:
        result.update(status="head_acquisition_guarded_stop", reason=str(exc))
    prior = dict(origin_m=package[:3, 3].tolist(), upright=package[:3, 2].tolist())
    _, colors, _ = points_and_pixels(before, nominal)
    for capture in result.get("accepted", []):
        with np.load(out / capture["file"], allow_pickle=False) as n:
            views = {}
            for camera in ("head", "right_head", "wrist"):
                k = np.asarray(n[camera + "_intrinsic_cv"], dtype=float).copy()
                k[:2, 2] -= .5
                views[camera] = (n[camera + "_depth_m"], n[camera + "_rgb"], k,
                                 inverse @ n[camera + "_world_from_camera_cv"])
        capture["prior_depth_support"] = confirm_projected_depth(views, prior, model, colors)
    report["status"] = result["status"]


def accepted_static_capture(observed, guard):
    return (observed["status"] == "head_acquisition_complete" and len(observed["accepted"]) == 2
            and guard.held() and observed["peak_target_shift_m"] <= .0001
            and observed["peak_target_turn_deg"] <= .05 and observed["peak_arm_drift_rad"] <= .001)


def supported_first_from_fused_depth(guard, shelf, target, before, nominal, search, model, out, *,
                                    package, held_grip, report, planner, asset, published, mode="first-segment",
                                    followup_receipt=None, truth_audit=False):
    from close_refit import rgb_bins
    from full_shelf_recovery_probe import matrix
    from full_shelf_visual_probe import points_and_pixels
    from post_close import refit_signed_held_can
    from short_bottle_observation_audit import HeldFrames
    from cola_supported_pivot import supported_pivot

    acquire_held_depth(guard, shelf, target, before, nominal, search, model, out,
                       package=package, held_grip=held_grip, report=report, planner=planner)
    observed = report["supported_hold_views"]
    if not accepted_static_capture(observed, guard):
        report["status"] = "fused_hold_capture_rejected"
        return
    _, colors, _ = points_and_pixels(before, nominal)
    palette = np.bincount(rgb_bins(colors), minlength=13)
    if not palette.sum():
        report["status"] = "fused_hold_color_evidence_missing"
        return
    axis = package[:3, 2]
    center = package[:3, 3] + axis * model.z[-1] / 2.
    prior = dict(status="signed_axis_tracked", final=dict(center=center, signed_axis=axis,
                                                          color_signature=palette / palette.sum(), tick=80))
    refit = refit_signed_held_can(HeldFrames(out), matrix(shelf), asset, prior,
                                 extra_observations=tuple(row["file"] for row in observed["accepted"]))
    report["fused_hold_refit"] = refit
    if (refit["status"] != "signed_held_refit" or refit["observed_shift_m"] > .001
            or refit["observed_axis_change_deg"] > 1.):
        report["status"] = "fused_hold_pose_rejected"
        return

    def fused_after(pose, *, capture_root=out, phase_report=report):
        from payload_geometry import visual_matrix

        truth_log = {} if truth_audit else None
        offset_log = {} if truth_audit == "camera-offsets" else None
        if truth_audit:
            first_truth = np.linalg.solve(matrix(shelf), matrix(target)).tolist()
        base_name = "cola_pivot_after.npz"
        if offset_log is not None:
            from held_truth_calibration import capture_offset_views
            offset_log[base_name] = capture_offset_views(guard.hold.env, capture_root, base_name, matrix(shelf))
        shifted = {}
        acquire_held_depth(guard, shelf, target, before, nominal, search, model, capture_root,
                           package=pose, held_grip=held_grip, report=shifted, planner=planner, after_motion=True,
                           truth_log=truth_log, offset_log=offset_log)
        observed_after = shifted["supported_hold_views"]
        phase_report["after_nudge_views"] = observed_after
        if not accepted_static_capture(observed_after, guard):
            raise Rejected("post-nudge stationary views did not qualify")
        pose_axis = pose[:3, 2]
        after_prior = dict(status="signed_axis_tracked", final=dict(
            center=pose[:3, 3] + pose_axis * model.z[-1] / 2., signed_axis=pose_axis,
            color_signature=palette / palette.sum(), tick=80))
        fit = refit_signed_held_can(HeldFrames(out, closed=capture_root / "cola_pivot_after.npz"),
                                    matrix(shelf), asset, after_prior,
                                    extra_observations=tuple(capture_root / row["file"] for row in observed_after["accepted"]))
        phase_report["fused_after_nudge_refit"] = fit
        if (fit["status"] != "signed_held_refit" or fit["observed_shift_m"] > .003
                or fit["observed_axis_change_deg"] > .8):
            raise Rejected("post-nudge fusion did not recover the intended held bottle")
        if truth_audit:
            from held_truth_calibration import compare_centers, reference_axis_local
            from recovery import Rejected as AuditRejected

            sources = [dict(frame="cola_pivot_after.npz", actor_shelf=first_truth)]
            sources.extend(dict(frame=v["file"], actor_shelf=truth_log[v["file"]]) for v in observed_after["accepted"])
            phase_report["offline_sim_truth_frames"] = sources
            try:
                reference = reference_axis_local(target, asset)
                phase_report["offline_sim_truth_reference"] = reference
                phase_report["offline_absolute_depth_check"] = compare_centers(
                    fit["center_slot_m"], fit["signed_axis_slot"], reference, sources)
                if offset_log is not None:
                    from held_truth_calibration import OFFSET_MM
                    sweeps = phase_report["offline_camera_offset_sweep"] = []
                    frames = [s["frame"] for s in sources]
                    for mm in OFFSET_MM:
                        paths = [capture_root / offset_log[name][str(mm)] for name in frames]
                        archive = HeldFrames(out, closed=paths[0])
                        raw, midpoint = [
                            refit_signed_held_can(archive, matrix(shelf), asset, after_prior,
                                                  extra_observations=tuple(paths[1:]), integer_mm_midpoint_probe=flag)
                            for flag in (False, True)]
                        row = dict(camera_offset_y_mm=mm, frames=[p.name for p in paths],
                                   raw_status=raw["status"], midpoint_status=midpoint["status"])
                        for label, fitted in (("raw", raw), ("midpoint", midpoint)):
                            if fitted["status"] == "signed_held_refit":
                                row[label] = compare_centers(fitted["center_slot_m"], fitted["signed_axis_slot"],
                                                             reference, sources)
                        sweeps.append(row)
            except (AuditRejected, ValueError, AttributeError) as exc:
                phase_report["offline_absolute_depth_check"] = dict(
                    status="absolute_depth_audit_failed", reason=str(exc), motion_authorized=False)
        up = np.asarray(fit["signed_axis_slot"])
        return visual_matrix(dict(origin_m=np.asarray(fit["center_slot_m"]) - .5 * model.z[-1] * up, upright=up))

    supported_pivot(guard, shelf, target, before, nominal, search, model, out, package=package,
                    held_grip=held_grip, planner=planner, published=published, mode=mode,
                    report=report, collision_surface=True, independent_held_fit=refit,
                    after_inboard_fit=fused_after if mode in ("inboard-feedback", "inboard-2mm-feedback") else None,
                    followup_receipt=followup_receipt)
