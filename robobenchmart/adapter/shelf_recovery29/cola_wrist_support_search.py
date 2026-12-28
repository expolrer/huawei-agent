"""Dry-screen reachable wrist rotations that can hold throughout a supported rise."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_supported_roll29 import screen_support_rise
from cola_replan_body_grasp import STATIONS
from cola_solver_comparison import checked_open_proof, checked_replay
from cola_supported_pivot import check_payload_path
from full_shelf_contact_bump96 import OUTER_EDGE_DIRECTION, bump, detect_grasp_target
from full_shelf_recipe_close96 import fit_local_bypass_pose, pose_distance, require_recipe, slow_interpolation
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import IMPULSES, run, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected
from screen_supported_roll_arm96 import common_closed_jaws
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf, require_arm_frames
from carry_check import contact_depths, verify_sweep


def rotated_tool(tool, origin, axis, degrees):
    delta = Rotation.from_rotvec(np.deg2rad(degrees) * axis).as_matrix()
    result = tool.copy()
    result[:3, :3] = delta @ tool[:3, :3]
    result[:3, 3] = origin + delta @ (tool[:3, 3] - origin)
    return result


def wrist_proposals(package, tip):
    contact_center = tip[:3, 3] + .024 * tip[:3, 2]
    yield ("original", 0., tip.copy())
    for angle in (4., -4., 8., -8., 12., -12., 16., -16.):
        yield ("bottle_axis", angle, rotated_tool(tip, package[:3, 3], package[:3, 2], angle))
        yield ("pad_center_pitch", angle, rotated_tool(tip, contact_center, tip[:3, 0], angle))


def level_jaw_offset(axis, meters):
    # Keep shelf height fixed while preserving the requested displacement along the jaw axis.
    horizontal = axis.copy()
    horizontal[2] = 0.
    leverage = float(horizontal @ axis)
    if leverage < .5:
        raise Rejected("closing axis is too steep for the bounded horizontal correction")
    return meters * horizontal / leverage


def pad_depth_proposals(tip, *, staged):
    angle, up, center_mm = (4., 3.5, 2.) if staged else (0., 0., 0.)
    pivot = tip[:3, 3] + .024 * tip[:3, 2]
    nominal = rotated_tool(tip, pivot, tip[:3, 0], angle)
    if staged:
        nominal[:3, 3] += level_jaw_offset(nominal[:3, 1], .001 * center_mm)
        nominal[2, 3] += .001 * up
    forward = nominal[:3, 2]
    # Separate the effect of deeper insertion from any floor conflict it creates.
    trials = ((.45, 0.), (.8, 0.), (1.3, 0.), (.8, .35), (1.3, .60), (1.8, .85)) if staged else (
        (.4, 0.), (.8, 0.), (1.2, 0.), (.8, .35), (1.2, .60), (-.8, 0.))
    for insert_mm, raise_mm in trials:
        shift = .001 * (insert_mm * forward + [0., 0., raise_mm])
        goal = nominal.copy()
        goal[:3, 3] += shift
        yield "pad_depth", angle, goal, dict(shelf_up_mm=up, jaw_axis_shift_mm=center_mm,
                                             insert_command_mm=insert_mm, extra_shelf_raise_mm=raise_mm,
                                             measured_axis_advance_mm=float(1000. * (forward @ shift)),
                                             shelf_delta_mm=(1000. * shift).tolist())


def checked_center_projection(path, expected, station):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("support-follow geometry proof SHA256 mismatch")
    doc = json.loads(raw)
    trial, = doc["trials"]
    view = trial["active_view"]
    row, = (r for r in view["rise"]["prospective_centers"] if r["shelf_shift_m"] == .0006)
    geometry = row.get("follow_rotation", {})
    if (doc["aligned_stations_sha256"] != station or trial["case"] != "cola" or trial["slot"] != [2, 1, 1]
            or trial["impulse"] != "cola_outer_edge" or view["arm_commands"] or view["closure_commands"]
            or row["status"] != "new_center_static_bilateral" or row["failed_shelf_x_m"]
            or geometry.get("status") != "supported_follow_geometry_candidate"
            or geometry["arm_sweep"].get("contact_proxy_m") != 0. or geometry["arm_sweep"]["checked_samples"] < 579):
        raise ValueError("new center was not checked against the complete support-follow envelope")
    return dict(sha256=expected, shelf_shift_m=row["shelf_shift_m"])


def recovery_proposals(package, tip, search):
    if search == "angles":
        for operation, angle, goal in wrist_proposals(package, tip):
            yield operation, angle, goal, {}
        return
    yield "original", 0., tip.copy(), {}
    if search == "entry_pad_depth_center":
        _, angle, pose, params = next(pad_depth_proposals(tip, staged=True))
        pose[0, 3] += .0006
        yield "centered_pad_depth", angle, pose, dict(params, shelf_center_shift_m=.0006)
    elif search in ("entry_pad_depth", "support_pad_depth"):
        yield from pad_depth_proposals(tip, staged=search == "entry_pad_depth")
    elif search == "support_band":
        for mm in (3., -3., 6., -6., 9., -9.):
            goal = tip.copy()
            goal[:3, 3] += mm * .001 * package[:3, 2]
            yield "axial_band", 0., goal, dict(axis_shift_mm=mm)
    elif search in ("support_center", "entry_center", "entry_center_level", "entry_center_pad_audit"):
        center = tip[:3, 3] + .024 * tip[:3, 2]
        angle = 0. if search == "support_center" else 4.
        audit = search == "entry_center_pad_audit"
        level = search == "entry_center_level" or audit
        heights = (3.5, 4.5) if level and not audit else ((0.,) if not angle else (3.5,))
        steps = ((2.,) if audit else (1., 2., 3.)) if level else (
            (1., -1., 2., -2., 3., -3.) if angle else (.15, -.15, .30, -.30, .6, -.6))
        nominal = rotated_tool(tip, center, tip[:3, 0], angle)
        axis = nominal[:3, 1]
        for up in heights:
            for mm in steps:
                delta = level_jaw_offset(axis, .001 * mm) if level else .001 * mm * axis
                goal = nominal.copy()
                goal[:3, 3] += delta
                goal[2, 3] += .001 * up
                yield search, angle, goal, dict(jaw_axis_shift_mm=mm, shelf_up_mm=up, at_constant_height=level)
    elif search in ("entry_clearance", "entry_clearance_refine"):
        center = tip[:3, 3] + .024 * tip[:3, 2]
        angles = (4.,) if search == "entry_clearance_refine" else (4., 8., -4.)
        offsets = (((3.5, 0.), (4.5, 0.), (6., 0.)) if search == "entry_clearance_refine"
                   else ((1.5, 0.), (3., 0.), (1.5, -2.), (3., -2.)))
        for angle in angles:
            rolled = rotated_tool(tip, center, tip[:3, 0], angle)
            for z, y in offsets:
                goal = rolled.copy()
                goal[:3, 3] += .001 * np.array([0., y, z])
                yield "pad_center_pitch", angle, goal, dict(shelf_up_mm=z, shelf_out_mm=-y)
    else:
        raise ValueError("unknown recovery proposal search")


def wrist_connector(tip, start, desired, limits):
    initial = tip(start)
    rotation = Rotation.from_matrix(desired[:3, :3] @ initial[:3, :3].T).as_rotvec()
    travel = desired[:3, 3] - initial[:3, 3]
    steps = max(1, int(np.ceil(max(np.linalg.norm(travel) / .001, np.linalg.norm(rotation) / np.deg2rad(.60)))))
    if steps > 48:
        raise Rejected("required local wrist movement exceeds the checked short approach")
    route = []
    last = start.copy()
    for t in np.linspace(0., 1., steps + 1)[1:]:
        goal = initial.copy()
        goal[:3, :3] = Rotation.from_rotvec(t * rotation).as_matrix() @ initial[:3, :3]
        goal[:3, 3] += t * travel
        lo = np.maximum.reduce((limits[:, 0] + 1e-7, last - .055, start - .28))
        hi = np.minimum.reduce((limits[:, 1] - 1e-7, last + .055, start + .28))
        if np.any(lo >= hi):
            raise Rejected("bound wrist connector exceeds measured arm travel")
        solution, error, angle = fit_local_bypass_pose(tip, goal, np.clip(last, lo, hi), lo, hi)
        if error > .00028 or angle > .12:
            raise Rejected(f"wrist inverse leaves the short connector at fraction {t:.3f}")
        route.append(solution.copy())
        last = solution
    return np.array(route)


def staged_wrist_route(tip, qpath, limits, transform, goal, front, evidence):
    inverse = np.linalg.inv(transform)
    seed = inverse @ tip(qpath[-1])
    delta = goal[:3, :3] @ seed[:3, :3].T
    for i in range(len(qpath) - 2, -1, -1):
        pre = inverse @ tip(qpath[i])
        center = pre[:3, 3] + .024 * pre[:3, 2]
        rotated = pre.copy()
        rotated[:3, :3] = delta @ pre[:3, :3]
        rotated[:3, 3] = center - .024 * rotated[:3, 2]
        # Reserve room for the palm to swing during rotation, not just at the end.
        angle = Rotation.from_matrix(delta).magnitude()
        if max(pre[1, 3], center[1], rotated[1, 3]) + .024 * angle > front - .005:
            continue
        distance = float(np.linalg.norm(goal[:3, 3] - rotated[:3, 3]))
        if distance > .140:
            continue
        break
    else:
        raise Rejected("no nearby archived palm and pad staging point outside the shelf front")

    count = max(1, int(np.ceil(distance / .035)))
    evidence.update(archived_index=i, shelf_front_y_m=front, palm_y_m=float(pre[1, 3]),
                    pad_y_m=float(center[1]), entry_distance_m=distance, entry_segments=count,
                    phase="outside_rotation_ik")
    turn = wrist_connector(tip, qpath[i], transform @ rotated, limits)
    evidence.update(rotation_samples=len(turn), phase="entry_ik")
    chunks = [turn]
    last = turn[-1]
    for index, t in enumerate(np.linspace(0., 1., count + 1)[1:], 1):
        evidence["current_entry_segment"] = index
        pose = goal.copy()
        pose[:3, 3] = (1. - t) * rotated[:3, 3] + t * goal[:3, 3]
        leg = wrist_connector(tip, last, transform @ pose, limits)
        chunks.append(leg)
        last = leg[-1]
    evidence["phase"] = "geometry_checks"
    return i, np.concatenate(chunks, axis=0)


def measured_jaw_seed(path, digest, probe, *, after_trim=False):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("held seed report digest differs")
    doc = json.loads(raw)
    t, = doc["trials"]
    g = t["active_view"]
    if (t["case"] != "cola" or t["slot"] != [2, 1, 1] or g.get("source_replay") != probe
            or not g.get("held_confirmed") or not g.get("encoder_closure", {}).get("latched")):
        raise ValueError("expected a measured bilateral grasp from the reviewed replay")
    if after_trim:
        trim = g.get("cola_supported_pivot", {}).get("trim_evidence", {}).get("stationary_trim", {})
        if trim.get("status") != "stationary_trim_response_measured":
            raise ValueError("measured-width comparison requires verified readings after the stationary trim")
        width = np.asarray(trim["after_jaws_m"])
    else:
        width = np.asarray(g["closure_contact_trace"][-1]["measured_jaws_m"])
    if width.shape != (2,) or not np.isfinite(width).all() or np.any((width < .030) | (width > .043)):
        raise ValueError("measured bilateral width is outside the reviewed cola range")
    return width


def checked_open_candidate(checker, start, qpath, i, tail, family, dt, proof):
    route = np.vstack((qpath[:i + 1], tail))
    if len(route) > 360:
        raise Rejected("candidate open route exceeds the reviewed frame budget")
    q = start[checker.indices]
    fallback_counts = proof["timing_attempts"] = []
    for factor in (3, 4, 5, 6):
        timed = slow_interpolation(q, route, factor)
        if len(timed) > 1080:
            break
        padded = np.vstack((q, q, timed, timed[-1]))
        speed = float(np.max(abs(np.diff(padded, axis=0))) / dt)
        acceleration = float(np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2)
        evidence = dict(speed_divisor=factor, command_count=len(timed), peak_speed_rad_s=speed,
                        peak_acceleration_rad_s2=acceleration)
        fallback_counts.append(evidence)
        if speed <= .9 and acceleration <= 2.5:
            proof.update(evidence)
            break
    else:
        raise Rejected("complete open route exceeds original joint speed or acceleration")
    if "speed_divisor" not in proof:
        raise Rejected("complete open route would exceed the original 1080-command budget")
    require_arm_frames(checker, q, timed, proof)
    rows = proof["sweeps"] = []
    for pose in family:
        checker.place(pose, start)
        if checker.world.check_collision():
            raise Rejected("complete open route has a colliding start")
        row = {}
        rows.append(row)
        verify_sweep(checker.world, q, timed, {}, evidence=row)
    proof.update(status="complete_open_only_route_checked", unscaled_arm_path_rad=route.tolist())


def screen(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, published,
           recipe, candidate, receipt, measured_jaws, measured_aperture=False, staged_wrist=False,
           proposal_search="angles", center_projection=None):
    frame = matrix(shelf)
    observation, _, _ = detect_grasp_target(before, sensor_views(settled, np.linalg.inv(frame)), nominal,
                                              search, model, connected_depth_refit=True, extend_lateral_refit=True)
    report = dict(status="no_wrist_with_supported_rise", source_replay=receipt, observation=observation,
                  arm_commands=0, closure_commands=0, candidates=[], measured_jaws_m=measured_jaws.tolist(),
                  measured_aperture_required=measured_aperture, staged_wrist=staged_wrist,
                  proposal_search=proposal_search)
    if center_projection is not None:
        report["center_projection"] = center_projection
    if "catalog_pose" not in observation:
        return dict(report, reason="no fresh, uniquely localized bottle")
    package = visual_matrix(observation["catalog_pose"])
    shift, tilt = pose_distance(np.asarray(recipe["visual_pose_shelf"]), package)
    if shift > .001 or tilt > 1.5:
        return dict(report, reason="fresh pose differs from the accepted open replay", shift_m=shift, tilt_deg=tilt)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    cell = cell_from_verified_shelf(published, nominal)
    checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    start, ids = checker.start.copy(), checker.indices
    qlimits = np.asarray(checker.pp.joint_limits)[ids]
    qpath = np.asarray(candidate["approach"]["arm_path_rad"])
    fk = checker.pp.pinocchio_model
    transform = checker.scene.plan_from_slot
    inverse = np.linalg.inv(transform)
    surface = model.support_points(144)

    def tip(arm):
        q = start.copy()
        q[ids] = arm
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    seed_tip = inverse @ tip(qpath[-1])
    report["source_closing_axis_shelf"] = seed_tip[:3, 1].tolist()
    family = np.array([package.copy() for _ in range(3)])
    family[:, 0, 3] += [0., -.001, .001]

    for operation, angle, goal, params in recovery_proposals(package, seed_tip, proposal_search):
        row = dict(operation=operation, angle_deg=angle, proposed_closing_axis_shelf=goal[:3, 1].tolist(), **params)
        report["candidates"].append(row)
        try:
            i = len(qpath) - 1
            if operation == "original":
                tail = qpath[-1:]
            elif staged_wrist:
                i, tail = staged_wrist_route(tip, qpath, qlimits, transform, goal, cell.front,
                                            row.setdefault("staging", {}))
            else:
                tail = wrist_connector(tip, qpath[i], transform @ goal, qlimits)
            q = start.copy()
            q[ids] = tail[-1]
            require_arm_frames(checker, qpath[i], tail, row)
            if proposal_search != "angles":
                endpoint = row.setdefault("open_endpoint_evidence", [])
                for pose in family:
                    checker.place(pose, q)
                    endpoint.append([dict(pair=pair, depth_m=depth)
                                     for pair, depth in sorted(contact_depths(checker.world).items())])
                if any(endpoint):
                    raise Rejected("open endpoint collides under the retained pose uncertainty")
            counts = []
            sweeps = row.setdefault("open_sweeps", [])
            for pose in family:
                q0 = start.copy()
                q0[ids] = qpath[i]
                checker.place(pose, q0)
                if checker.world.check_collision():
                    raise Rejected("open wrist reference collides under the retained pose uncertainty")
                sweep = {}
                sweeps.append(sweep)
                counts.append(verify_sweep(checker.world, qpath[i], tail, {}, evidence=sweep))
            row["open_tail_samples"] = counts
            if center_projection is not None and operation == "centered_pad_depth":
                proof = row["full_open_only_proof"] = dict(status="repair_required")
                try:
                    checked_open_candidate(checker, start, qpath, i, tail, family,
                                           float(hold.env.control_timestep), proof)
                except Rejected as exc:
                    proof["reason"] = str(exc)
            q[checker.jaws] = measured_jaws
            closed, detail = common_closed_jaws(checker, package, q, start[checker.jaws],
                                                contact_coordinates=proposal_search in ("entry_center_pad_audit",
                                                                                        "entry_pad_depth",
                                                                                        "support_pad_depth"))
            row["common_pad_geometry"] = detail
            if closed is None:
                raise Rejected(detail["reason"])
            if np.max(abs(closed[checker.jaws] - measured_jaws)) > .00075:
                raise Rejected("dry grasp requires an aperture outside the measured-width neighborhood")
            total_inset = float((measured_jaws - closed[checker.jaws]).sum())
            row["total_dry_aperture_reduction_m"] = total_inset
            if measured_aperture and total_inset > .00005:
                if proposal_search == "entry_pad_depth" and params.get("insert_command_mm") == .45 and total_inset <= .00065:
                    proof = row["full_open_only_proof"] = dict(status="repair_required")
                    try:
                        checked_open_candidate(checker, start, qpath, i, tail, family,
                                               float(hold.env.control_timestep), proof)
                    except Rejected as exc:
                        proof["reason"] = str(exc)
                raise Rejected("dry grasp would close more than the observed aperture permits")

            checker.start = closed
            for follow in (False, True):
                payload, checked, attempts = screen_support_rise(checker, package, surface, limits, model.z[-1],
                                                                0. if measured_aperture else .00030,
                                                                coupled_lateral=True, wrist_follow=follow)
                row.setdefault("rise_screen", []).append(dict(wrist_follow=follow, attempts=attempts))
                if checked is None:
                    continue
                if not check_payload_path(checker, package, payload, surface, limits, checked, deck_faces_only=True):
                    continue
                require_arm_frames(checker, closed[ids], np.asarray(checked["arm_path_rad"]), checked)
                row.update(rise_geometry=checked, terminal_arm_rad=q[ids].tolist(), open_tail_arm_rad=tail.tolist(),
                           status="dry_common_pads_and_supported_rise_checked")
                report["status"] = row["status"]
                break
        except Rejected as exc:
            row["reason"] = str(exc)
        finally:
            checker.start = start
            checker.place(package, start)
            (out / "cola_wrist_support_progress.json").write_text(json.dumps(report, allow_nan=False) + "\n",
                                                                 encoding="utf-8")
        if report["status"] != "no_wrist_with_supported_rise":
            break
    return report


def read_open_candidate(path, digest, receipt, station):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("open-candidate proof SHA256 mismatch")
    report = json.loads(raw)
    trial, = report["trials"]
    view = trial["active_view"]
    if (report["aligned_stations_sha256"] != station or trial["case"] != "cola" or trial["slot"] != [2, 1, 1]
            or trial["impulse"] != "cola_outer_edge" or view["source_replay"] != receipt
            or view["proposal_search"] not in ("entry_pad_depth", "entry_pad_depth_center")
            or view["arm_commands"] or view["closure_commands"]):
        raise ValueError("open-candidate proof belongs to a different station or trial")
    if view["proposal_search"] == "entry_pad_depth_center" and view["center_projection"]["shelf_shift_m"] != .0006:
        raise ValueError("open-candidate center differs from the reviewed support projection")
    row, = (row for row in view["candidates"] if row.get("insert_command_mm") == .45)
    proof = row["full_open_only_proof"]
    path = np.asarray(proof["unscaled_arm_path_rad"])
    if (proof["status"] != "complete_open_only_route_checked" or path.ndim != 2
            or path.shape[1] != 7 or not 1 <= len(path) <= 360 or not np.isfinite(path).all()
            or not 0. <= proof["peak_speed_rad_s"] <= .9 or not 0. <= proof["peak_acceleration_rad_s2"] <= 2.5
            or proof["speed_divisor"] not in (3, 4, 5, 6) or proof["command_count"] > 1080
            or proof["command_count"] != len(path) * proof["speed_divisor"] or len(proof["sweeps"]) != 3
            or any(r["failure"] or r["sampled"] != 2 * proof["command_count"] for r in proof["sweeps"])):
        raise ValueError("open-only proof is missing complete checked approach evidence")
    return dict(approach=dict(arm_path_rad=path.tolist()), slowdown=proof["speed_divisor"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "reference", "replay", "open-proof", "held-proof", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("reference", "replay", "open-proof", "held-proof"):
        p.add_argument("--" + name + "-sha256", required=True)
    p.add_argument("--replay-kind", choices=("optical", "axial"), required=True)
    p.add_argument("--host", choices=STATIONS, required=True)
    p.add_argument("--measured-aperture", action="store_true")
    p.add_argument("--staged-wrist", action="store_true")
    p.add_argument("--proposal-search", choices=("angles", "support_band", "entry_clearance", "entry_clearance_refine",
                                                   "support_center", "entry_center", "entry_center_level",
                                                   "entry_center_pad_audit", "entry_pad_depth", "support_pad_depth",
                                                   "entry_pad_depth_center"),
                   default="angles")
    p.add_argument("--center-geometry-proof", type=Path)
    p.add_argument("--center-geometry-proof-sha256")
    a = p.parse_args()
    if a.staged_wrist and not a.measured_aperture:
        p.error("--staged-wrist requires measured post-trim aperture")
    if a.proposal_search != "angles" and not a.measured_aperture:
        p.error("new recovery proposals require measured post-trim aperture")
    if a.proposal_search.startswith("entry_") and not a.staged_wrist:
        p.error("entry clearance trials require the same archived outside staging rule")
    if (bool(a.center_geometry_proof) != bool(a.center_geometry_proof_sha256)
            or bool(a.center_geometry_proof) != (a.proposal_search == "entry_pad_depth_center")
            or a.center_geometry_proof and a.host != "96"):
        p.error("centered entry requires the matching 96 support-follow proof")
    root = a.root.resolve(strict=True)
    station = a.aligned_stations.resolve(strict=True)
    digest = STATIONS[a.host]
    if hashlib.sha256(station.read_bytes()).hexdigest() != digest:
        p.error("dataset station does not match the selected host")
    center_projection = (checked_center_projection(a.center_geometry_proof, a.center_geometry_proof_sha256, digest)
                         if a.center_geometry_proof else None)
    doc, reference, original = require_recipe(a.reference, a.reference_sha256, "cola", "cola_outer_edge")
    if doc["aligned_stations_sha256"] != digest:
        p.error("grasp recipe must come from the current host")
    recipe, candidate, receipt = checked_replay(a.replay, a.replay_sha256, digest, reference, original,
                                               replay_kind=a.replay_kind)
    checked_open_proof(a.open_proof, a.open_proof_sha256, receipt, digest)
    jaws = measured_jaw_seed(a.held_proof, a.held_proof_sha256, receipt, after_trim=a.measured_aperture)
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    profile = "cola_outer_edge"
    IMPULSES[profile] = (0., 0.)
    try:
        scanner = partial(screen, planner=a.planner.resolve(strict=True), published=shelf, recipe=recipe,
                          candidate=candidate, receipt=receipt, measured_jaws=jaws,
                          measured_aperture=a.measured_aperture, staged_wrist=a.staged_wrist,
                          proposal_search=a.proposal_search, center_projection=center_projection)
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", a.out.resolve(),
            "cuda:0", "cola", True, profile, published_shelf=shelf, aligned_stations=(station, digest),
            scan=scanner, disturbance=partial(bump, speed_budget=None, horizontal_direction=OUTER_EDGE_DIRECTION))
    finally:
        del IMPULSES[profile]


if __name__ == "__main__":
    main()
