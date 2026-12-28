"""Screen a higher carrying-independent contact under the existing finger load limit."""

from functools import partial
from itertools import product

import numpy as np

from cherry_body_support29 import ideal_support_set, righting_axis
from cola_contact_torque import (cone_torque_lever, gravity_against_righting, nominal_torque_witness,
                                 radial_contact_load)
from cola_supported_pivot import check_payload_path, collision_support_points, righting_path
from full_shelf_supported_transfer import screen_grasps
from recovery import Rejected
from screen_supported_roll_arm96 import roll_arm_path
from shelf_arm_frames import require_arm_frames


def one_pad_righting_envelope(pose, model, hull, center, weight, deck_z):
    # Optimistic bounds rank contact positions; they do not admit a finger or authorize motion.
    axis = righting_axis(pose)
    support = ideal_support_set(pose, hull)
    body_axis = pose[:3, 2]
    down = -np.array([0., 0., 1.]) + body_axis * body_axis[2]
    down /= np.linalg.norm(down)
    across = np.cross(body_axis, down)
    gravity = np.vstack([gravity_against_righting(center + shift * body_axis, weight, support, axis)
                        for shift in (-.001, 0., .001)]).max(axis=0)
    rows = []
    for fraction in np.linspace(.45, .98, 54):
        height = fraction * model.z[-1]
        radius = np.interp(height, model.z, model.radius)
        for degrees in range(-85, 90, 5):
            theta = np.deg2rad(degrees)
            radial = np.cos(theta) * down + np.sin(theta) * across
            point = pose[:3, 3] + height * body_axis + radius * radial
            if point[2] - deck_z < .002:
                continue
            inward = radial_contact_load(point, pose, model)
            if inward[2] <= 0.:
                continue
            direction = np.cross(axis, point - support)
            normal = 1.5 * (direction @ inward) - gravity
            mu_bound = np.array([[1.5 * cone_torque_lever(v, inward, mu) for v in direction]
                                 for mu in (.5, 1.)]) - gravity
            ideal = 1.5 * np.linalg.norm(direction, axis=1) - gravity
            rows.append(dict(fraction=float(fraction), radial_deg=degrees, clearance_above_deck_m=float(point[2] - deck_z),
                             normal_slack_nm=float(normal.min()), friction_slack_nm=mu_bound.min(axis=1).tolist(),
                             arbitrary_direction_slack_nm=float(ideal.min())))
    return dict(status="offline_one_pad_torque_envelope", arm_commands=0, geometry_bound_only=True,
                force_cap_n=1.5, support_points=len(support), worst_gravity_nm=float(gravity.max()),
                rows=len(rows), normal_can_balance=sum(r["normal_slack_nm"] >= 0. for r in rows),
                friction_can_balance=[sum(r["friction_slack_nm"][i] >= 0. for r in rows) for i in (0, 1)],
                arbitrary_direction_can_balance=sum(r["arbitrary_direction_slack_nm"] >= 0. for r in rows),
                best_normal=sorted(rows, key=lambda r: -r["normal_slack_nm"])[:5],
                best_friction=sorted(rows, key=lambda r: -r["friction_slack_nm"][-1])[:5])


def above_deck_pair_envelope(pose, model, hull, center, weight, deck_z, *, include_candidates=False):
    axis = righting_axis(pose)
    support = ideal_support_set(pose, hull)
    body_axis = pose[:3, 2]
    up = np.array([0., 0., 1.]) - body_axis * body_axis[2]
    up /= np.linalg.norm(up)
    side = np.cross(body_axis, up)
    gravity = np.vstack([gravity_against_righting(center + dx * body_axis, weight, support, axis)
                         for dx in (-.001, 0., .001)]).max(axis=0)
    dat = []
    for fraction in np.linspace(.15, .98, 42):
        h = fraction * model.z[-1]
        radius = np.interp(h, model.z, model.radius)
        for deg in range(-90, 91, 15):
            theta = np.deg2rad(deg)
            target = pose[:3, 3] + h * body_axis + radius * (np.cos(theta) * up + np.sin(theta) * side)
            if target[2] - deck_z < .012:
                continue
            inward = radial_contact_load(target, pose, model)
            moments = np.cross(axis, target - support)
            envelope = np.array([[1.5 * cone_torque_lever(r, inward, mu) for r in moments]
                                 for mu in (0., .5, 1.)])
            dat.append((fraction, deg, target, inward, envelope))
    total, counts, best = 0, np.zeros(3, dtype=int), [None, None, None]
    moderate = []
    for i, (a, deg_a, pt_a, inward_a, bound_a) in enumerate(dat):
        for b, deg_b, pt_b, inward_b, bound_b in dat[i + 1:]:
            difference = pt_b - pt_a
            gap = np.linalg.norm(difference)
            if (not .018 <= gap <= .10 or abs(a - b) * model.z[-1] > .045
                    or inward_a @ inward_b > -.20):
                continue
            closing_axis = difference / gap
            if inward_a @ closing_axis < .35 or inward_b @ -closing_axis < .35:
                continue
            total += 1
            margin = (bound_a + bound_b - gravity).min(axis=1)
            counts += margin >= 0.

            def candidate(m):
                return dict(slack_nm=float(m), fractions=[float(a), float(b)],
                            upper_clock_deg=[deg_a, deg_b], separation_m=float(gap),
                            points_shelf_m=[pt_a.tolist(), pt_b.tolist()],
                            directions_shelf=[inward_a.tolist(), inward_b.tolist()])

            if include_candidates and margin[1] >= 0.:
                moderate.append(candidate(margin[1]))
            for k, m in enumerate(margin):
                if best[k] is None or m > best[k]["slack_nm"]:
                    best[k] = candidate(m)
    result = dict(status="offline_above_deck_pair_envelope", arm_commands=0, geometry_bound_only=True,
                  force_cap_per_finger_n=1.5, surface_points=len(dat), proposed_pairs=total,
                  worst_gravity_nm=float(gravity.max()), optimistic_friction=[0., .5, 1.],
                  conditionally_balancing_pairs=counts.tolist(), strongest=best)
    if include_candidates:
        result["moderate_friction_pairs"] = sorted(moderate, key=lambda item: -item["slack_nm"])
    return result


def audit_one_pad_moment(hold, shelf, target, pose, model, cell, *, planner, overhead_pair=False, portfolio=False):
    from sapien.physx import PhysxRigidDynamicComponent

    from full_shelf_recovery_probe import matrix
    from shared_exit import SharedExitCheck

    frame = matrix(shelf)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    body = target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
    gravity = frame[:3, :3].T @ np.asarray(hold.env.scene.px.get_config().gravity, dtype=float)
    center = (pose @ body.cmass_local_pose.to_transformation_matrix())[:3, 3]
    evaluate = partial(above_deck_pair_envelope, include_candidates=portfolio) if overhead_pair else one_pad_righting_envelope
    result = evaluate(pose, model, collision_support_points(checker.scene),
                      center, float(body.get_mass()) * gravity, cell.floor)
    if portfolio:
        return screen_upper_pair_portfolio(hold, shelf, target, pose, model, cell, planner, checker, result)
    return dict(result, offline_mass_kg=float(body.get_mass()), center_shelf_m=center.tolist())


def screen_upper_pair_portfolio(hold, shelf, target, pose, model, cell, planner, checker, envelope):
    rows = envelope["moderate_friction_pairs"]
    result = dict(status="no_moderate_friction_overhead_route", arm_commands=0, closure_commands=0,
                  proposed_pairs=len(rows), candidates=[], earliest_stop=None)
    if len(rows) > 64:
        return dict(result, status="dry_portfolio_exceeds_reviewed_budget")
    for row in rows:
        frame = dict(visual_pose_shelf=pose.tolist(), pair_shelf_m=row["points_shelf_m"], free_approach=True)
        audit = screen_overhead_pair_geometry(hold, shelf, target, pose, model, cell, planner=planner,
                                             proof=frame, checker=checker)
        result["candidates"].append(dict(row, geometry=audit))
        if audit["status"] == "overhead_endpoint_and_approach_checked":
            result.update(status="dry_moderate_friction_overhead_route_found", earliest_stop=len(result["candidates"]))
            break
    return result


def screen_overhead_pair_geometry(hold, shelf, target, pose, model, cell, *, planner, proof, checker=None):
    from scipy.spatial.transform import Rotation

    from cherry_visual_retarget29 import wrist_ik_goals
    from dataset_station import as_array
    from full_shelf_recovery_probe import matrix
    from full_shelf_supported_transfer import open_approach_preview
    from shared_exit import SharedExitCheck
    from shelf_arm_frames import ShelfArmFrames

    if checker is None:
        checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
        checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    elif not getattr(checker, "shelf_arm_frames", None):
        checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    reference = np.asarray(proof["visual_pose_shelf"])
    report = dict(status="overhead_pair_geometry_not_admitted", arm_commands=0, closure_commands=0, candidates=[])
    if (np.linalg.norm(pose[:3, 3] - reference[:3, 3]) > .0006
            or Rotation.from_matrix(reference[:3, :3] @ pose[:3, :3].T).magnitude() > np.deg2rad(.75)):
        return dict(report, reason="fresh visual bottle pose does not reproduce the torque evidence")
    endpoints = as_transported_pair(proof["pair_shelf_m"], reference, pose)
    local_axis = endpoints[1] - endpoints[0]
    gap = np.linalg.norm(local_axis)
    local_axis /= gap
    center = endpoints.mean(axis=0)
    plan = checker.scene.plan_from_slot
    tip = plan[:3, :3] @ center + plan[:3, 3]
    initial = checker.start.copy()
    active = checker.b.agent.robot.get_active_joints()[4:]
    limits = np.stack([as_array(active[i].get_limits())[0] for i in checker.indices])
    shifts = ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001))
    variants = [pose.copy() for _ in shifts]
    for hypothesis, (dx, dy) in zip(variants, shifts):
        hypothesis[:2, 3] += [dx, dy]
    down = np.array([0., 0., -1.])
    tilts = (0.,) if proof.get("free_approach") else (0., -20., 20., -40., 40.)
    for flipped, pitch, local_z in product((1., -1.), tilts, (.022, .030)):
        close = flipped * local_axis
        approach = down - close * (close @ down)
        approach /= np.linalg.norm(approach)
        approach = Rotation.from_rotvec(np.deg2rad(pitch) * close).apply(approach)
        basis = np.column_stack((np.cross(close, approach), close, approach))
        row = dict(finger_assignment=flipped, tilt_from_above_deg=pitch, pad_axial_m=local_z, branches=[])
        report["candidates"].append(row)
        try:
            if proof.get("free_approach"):
                goals = upper_directed_ik(checker, pose, initial, tip, plan[:3, :3] @ close,
                                          plan[:3, :3] @ down, local_z, limits, row)
            else:
                goals = wrist_ik_goals(checker, pose, initial, tip, plan[:3, :3] @ basis,
                                      np.array([0., 0., local_z]), limits, row, seeds=12)
        except Rejected as exc:
            row["reason"] = str(exc)
            continue
        for q in goals[:2]:
            entry = dict(status="overhead_pair_branch_not_admitted")
            row["branches"].append(entry)
            try:
                require_arm_frames(checker, q[checker.indices], q[None, checker.indices], entry)
                pads = [checker.pad_contact(shift, q, gap / 2., max_jaw_step_m=.00020) for shift in variants]
                entry["bilateral_pose_cases"] = len(pads)
                entry["approach"] = open_approach_preview(checker, variants, q, False,
                                                           float(hold.env.control_timestep), staged_insertion=True,
                                                           pose_labels=shifts)
                if entry["approach"]["status"] != "open_approach_checked":
                    continue
                entry["status"] = "overhead_endpoint_and_approach_checked"
                report.update(status=entry["status"], selected=len(report["candidates"]) - 1)
                return report
            except Rejected as exc:
                entry["reason"] = str(exc)
            finally:
                checker.start = initial.copy()
                checker.place(pose, initial)
    return report


def as_transported_pair(points, reference, observed):
    return ((np.asarray(points) - reference[:3, 3]) @ reference[:3, :3]
            @ observed[:3, :3].T + observed[:3, 3])


def upper_directed_ik(checker, pose, start, tip, close, down, local_z, limits, row):
    from scipy.optimize import least_squares

    from cherry_visual_retarget29 import palm_matrix

    idx = checker.indices
    lo, hi = limits[:, 0], limits[:, 1]
    baseline = start[idx].copy()
    attempts = row["direction_only_ik_attempts"] = []
    goals = []

    def arm_geometry(arm):
        q = start.copy()
        q[idx] = arm
        palm = palm_matrix(checker, q)
        return q, palm[:3, 3] + local_z * palm[:3, 2], palm[:3, 1], palm[:3, 2]

    for shoulder, elbow, roll in product((-.28, 0., .28), (-.4, .4), (-1.05, 0., 1.05)):
        seed = baseline.copy()
        seed[[0, 3, 6]] += [shoulder, elbow, roll]
        seed = np.clip(seed, lo, hi)

        def residual(arm):
            _, midpoint, jaw, forward = arm_geometry(arm)
            return np.r_[3. * (midpoint - tip), .025 * (jaw - close),
                         .035 * max(0., .68 - forward @ down), .001 * (arm - seed)]

        fit = least_squares(residual, seed, bounds=(lo, hi), max_nfev=95,
                            ftol=1e-9, xtol=1e-8, gtol=1e-8)
        q, midpoint, jaw, forward = arm_geometry(fit.x)
        pos_err = np.linalg.norm(midpoint - tip)
        axis_err = np.rad2deg(np.arccos(np.clip(jaw @ close, -1., 1.)))
        approach = float(forward @ down)
        item = dict(midpoint_error_m=float(pos_err), axis_error_deg=float(axis_err), down_projection=approach,
                    status="directed_ik_constraints_unmet")
        attempts.append(item)
        if pos_err > .00065 or axis_err > 7. or approach < .55:
            continue
        checker.place(pose, q)
        hits = checker.world.check_collision()
        if hits:
            item["status"] = "directed_ik_reachable_in_collision"
            item["collision_pairs"] = [list(x) for x in sorted(
                {tuple(sorted((hit.link_name1, hit.link_name2))) for hit in hits})]
            continue
        item["status"] = "directed_ik_reachable_without_collision"
        if all(np.max(abs(old[idx] - q[idx])) > .035 for old in goals):
            goals.append(q)
    row["stand_off_branches"] = len(goals)
    return sorted(goals, key=lambda q: np.linalg.norm(q[idx] - baseline))


def load_case(checker, pose, model, closed, surface, *, weight_n=3.093):
    start = checker.start.copy()
    try:
        checker.start = closed
        evidence = nominal_torque_witness(checker, model, pose)
    finally:
        checker.start = start
    support = ideal_support_set(pose, surface)
    axis = righting_axis(pose)
    contacts = evidence["nominal_pad_geometry"]
    center = pose[:3, 3] + .5 * model.z[-1] * pose[:3, 2]
    estimates = []
    for fraction in (.4, .5, .6):
        plausible_com = center + (fraction - .5) * model.z[-1] * pose[:3, 2]
        resisting = gravity_against_righting(plausible_com, [0., 0., -weight_n], support, axis)
        bounds = []
        for pivot in support:
            bound = []
            for mu in (0., .5, 1.):
                moments = [np.cross(axis, np.asarray(p["point_shelf_m"]) - pivot) for p in contacts.values()]
                bound.append(1.5 * sum(cone_torque_lever(v, np.asarray(p["inward_shelf"]), mu)
                                       for v, p in zip(moments, contacts.values())))
            bounds.append(bound)
        envelope = np.asarray(bounds)
        estimates.append(dict(com_axial_fraction=fraction, resisting_nm=resisting.tolist(),
                              upper_nm_per_friction=envelope.tolist(),
                              worst_slack_nm=(envelope - resisting[:, None]).min(axis=0).tolist()))
    return dict(status=evidence["status"], contacts=contacts, friction_cases=[0., .5, 1.],
                estimates=estimates, geometry_bound_only=True)


def supported_shoulder(checker, pose, q, pads, *, model, cell):
    closed = q.copy()
    closed[checker.jaws] = pads["jaws_m"]
    hull = collision_support_points(checker.scene)
    load = load_case(checker, pose, model, closed, hull)
    record = dict(status="shoulder_supported_prefix_rejected", static_torque=load)
    if min(row["worst_slack_nm"][-1] for row in load["estimates"]) < 0.:
        return dict(record, reason="upper moment bound does not cover the tested gravity cases")
    limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    path = righting_path(pose, hull, cell.floor)[:4]
    payload = record["payload"] = {}
    if not check_payload_path(checker, pose, path, hull, limits, payload, deck_faces_only=True,
                              take_witness=True, deck_plane_uncertainty=True):
        return dict(record, reason=payload["reason"])
    arm = record["arm"] = roll_arm_path(checker, pose, path, closed, hull, limits, transport=True,
                                        samples_per_segment=16, smooth_segments=True, local_ik=True,
                                        contact_proxy_m=.00030)
    if arm["status"] != "roll_arm_geometry_checked":
        return dict(record, reason=arm["reason"])
    route = np.asarray(arm["arm_path_rad"])
    require_arm_frames(checker, route[0], route[1:], record)
    return dict(record, status="shoulder_supported_prefix_checked")


def screen_shoulders(hold, shelf, target, fit, points, nominal, model, cell, *, planner, oblique=False,
                     staggered=False):
    mode = ("short_bottle_mid_torque" if staggered else
            "short_bottle_oblique_leverage" if oblique else "short_bottle_shoulder")
    return screen_grasps(hold, shelf, target, fit, points, nominal, model, planner,
                         diagnose=True, check_approach=True, approach_mode=mode,
                         recenter=True, staged_insertion=True, shelf_cell=cell,
                         supported_probe=partial(supported_shoulder, model=model, cell=cell))


def screen_local_torque(checker, pose, closed, model, cell, dt):
    from itertools import product

    from scipy.spatial.transform import Rotation
    from cherry_visual_retarget29 import palm_matrix
    from full_shelf_supported_transfer import open_approach_preview
    from screen_supported_roll_arm96 import bounded_local_ik

    seed = checker.start.copy()
    seed[checker.indices] = closed[checker.indices]
    base = palm_matrix(checker, seed)
    plan = checker.scene.plan_from_slot
    axial = plan[:3, :3] @ pose[:3, 2]
    limits = checker.pp.joint_limits
    hull = collision_support_points(checker.scene)
    result = dict(status="local_torque_no_qualified_grasp", commands=0, candidates=[])
    for shift, roll in product((0., -.0015, .0015, -.003, .003), (0., -4., 4., -8., 8., -12., 12.)):
        goal = base.copy()
        goal[:3, :3] = base[:3, :3] @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
        goal[:3, 3] += axial * shift
        row = dict(axial_shift_m=shift, wrist_roll_deg=roll)
        result["candidates"].append(row)
        q, row["local_ik"] = bounded_local_ik(lambda joints: palm_matrix(checker, joints), goal, seed,
                                              checker.indices, limits)
        if q is None:
            continue
        checker.place(pose, q)
        collisions = checker.world.check_collision()
        if collisions:
            row["open_endpoint_pairs"] = [sorted([hit.link_name1, hit.link_name2]) for hit in collisions[:8]]
            continue
        try:
            require_arm_frames(checker, q[checker.indices], q[None, checker.indices], row)
            center = .5 * model.z[-1] + shift
            radius = float(np.interp(center, model.z, model.radius))
            jaw = plan[:3, :3].T @ palm_matrix(checker, q)[:3, 1]
            hypotheses = [pose.copy() for _ in range(3)]
            hypotheses[1][:3, 3] -= .001 * jaw
            hypotheses[2][:3, 3] += .001 * jaw
            pads = [checker.pad_contact(body, q, radius) for body in hypotheses]
            row["bilateral_pose_cases"] = len(pads)
            q_closed = q.copy()
            q_closed[checker.jaws] = pads[0]["jaws_m"]
            row["moment"] = load_case(checker, pose, model, q_closed, hull)
            if min(r["worst_slack_nm"][-1] for r in row["moment"]["estimates"]) < 0.:
                row["reason"] = "optimistic moment bound below the modeled gravity load"
                continue
            approach = row["approach"] = open_approach_preview(checker, hypotheses, q, False, dt,
                                                               staged_insertion=True)
            if approach["status"] != "open_approach_checked":
                continue
            row["turn"] = supported_shoulder(checker, pose, q, pads[0], model=model, cell=cell)
            if row["turn"]["status"] == "shoulder_supported_prefix_checked":
                result.update(status="local_torque_geometry_checked", selected=len(result["candidates"]) - 1)
                break
        except Rejected as exc:
            row["reason"] = str(exc)
    return result


def head_shoulder_visibility(hold, shelf, target, fitted, points, model, crop, out, *, planner):
    from cherry_head_acquisition import sample_head_views
    from full_shelf_recipe_close96 import LiveGuard
    from full_shelf_recovery_probe import matrix
    from full_shelf_visual_probe import points_and_pixels
    from payload_geometry import visual_matrix
    from short_bottle_upright_audit import read_views

    package = visual_matrix(fitted)
    frame = matrix(shelf)
    inv = np.linalg.inv(frame)
    report = {}

    def bands(surface):
        rel = surface - package[:3, 3]
        h = rel @ package[:3, 2]
        r = np.linalg.norm(rel - h[:, None] * package[:3, 2], axis=1)
        keep = model.residual(np.c_[h, r]) <= .004
        axial = h[keep]
        return {str(f): [int(np.count_nonzero((axial >= f * model.z[-1] - .012) & (axial <= f * model.z[-1] - .002))),
                         int(np.count_nonzero((axial >= f * model.z[-1] + .002) & (axial <= f * model.z[-1] + .012)))]
                for f in (.76, .81, .86)}

    try:
        with LiveGuard(hold, shelf, target) as guard:
            sample_head_views(guard, frame, planner, package, hold.joints_now()[4:11].copy(),
                              float(hold.command[7]), out, "open_shoulder", report, goals=((-.16, .11), (.16, .11)))
    except Rejected as exc:
        report.update(status="head_shoulder_guarded_stop", reason=str(exc))
    report["reference_band_points"] = bands(points)
    report["head_capture_band_points"] = []
    for entry in report.get("accepted", []):
        pair = read_views(out / entry["file"], inv)
        stats = dict(capture=entry["file"])
        for name in ("head", "right_head"):
            try:
                observed, _, _ = points_and_pixels({name: pair[name]}, crop)
                stats[name] = bands(observed)
            except Rejected as exc:
                stats[name] = dict(reason=str(exc))
        report["head_capture_band_points"].append(stats)
    return report


def head_fused_shoulder(hold, shelf, target, fitted, points, labels, nominal, model, crop, cell, out, *, planner):
    from full_shelf_recovery_probe import matrix
    from short_bottle_shoulder_fusion import fuse_supported_patches
    from short_bottle_upright_audit import read_views

    head = head_shoulder_visibility(hold, shelf, target, fitted, points, model, crop, out, planner=planner)
    report = dict(status="head_shoulder_fusion_not_admitted", head_shoulder=head, closure_commands=0)
    if (head["status"] != "head_acquisition_complete" or len(head["accepted"]) < 2
            or head["peak_target_shift_m"] > .0001 or head["peak_target_turn_deg"] > .1):
        return report
    inv = np.linalg.inv(matrix(shelf))
    captures = []
    for accepted in head["accepted"]:
        name = accepted["file"]
        seen = read_views(out / name, inv)
        captures.extend((name + "/" + camera, seen[camera]) for camera in ("head", "right_head"))
    try:
        audit, fused = fuse_supported_patches(points, labels, captures, crop, fitted, model)
    except Rejected as exc:
        return dict(report, reason=str(exc))
    report["fusion"] = audit
    opened = [key for key, value in audit["fused_bands"].items()
              if value["axial_gate"] and not audit["original_bands"][key]["axial_gate"]]
    if not opened:
        return dict(report, reason="no new axial band passed unique depth coverage")
    result = screen_shoulders(hold, shelf, target, fitted, fused, nominal, model, cell, planner=planner, oblique=True)
    return dict(report, status=result["status"], new_axial_bands=opened, shoulder_screen=result)


def screen_inboard_slide(checker, pose, closed, model, cell, *, deck_mesh):
    import trimesh

    from short_bottle_supported import verified_flat_deck_witness

    limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    hull = collision_support_points(checker.scene)
    catalog = model.support_points(144)
    mesh = trimesh.load(deck_mesh, force="scene").to_mesh()
    witness, _ = verified_flat_deck_witness(mesh, cell)
    direction = -1. if (pose[0, 3] + .5 * model.z[-1] * pose[0, 2]) > .5 * (cell.x_min + cell.x_max) else 1.
    record = dict(status="inboard_slide_not_admitted", inward_x_sign=direction, trials=[], robot_commands=0)
    try:
        record["original_contact_moment"] = load_case(checker, pose, model, closed, hull)
    except Rejected as exc:
        record["original_contact_reason"] = str(exc)
    distance = .036
    path = np.repeat(pose[None], 37, axis=0)
    path[:, 0, 3] += direction * np.linspace(0., distance, len(path))
    for count in (37, 25, 13):
        trial = dict(requested_inboard_m=(count - 1) * .001, payload={})
        record["trials"].append(trial)
        prefix = path[:count]
        if not check_payload_path(checker, pose, prefix, hull, limits, trial["payload"],
                                  independently_check=catalog, take_witness=True, deck_faces_only=True,
                                  flat_mesh_witness=witness, deck_plane_uncertainty=True):
            continue
        try:
            arm = trial["arm"] = roll_arm_path(checker, pose, prefix, closed, hull, limits, transport=True,
                                              samples_per_segment=3, local_ik=True)
            if arm["status"] != "roll_arm_geometry_checked":
                continue
            route = np.asarray(arm["arm_path_rad"])
            require_arm_frames(checker, route[0], route[1:], trial)
        except Rejected as exc:
            trial["arm_rejection"] = str(exc)
            continue
        return dict(record, status="inboard_slide_geometry_checked", terminal_shelf_pose=prefix[-1].tolist(),
                    supported_slide_m=trial["requested_inboard_m"])
    return record


def screen_one_finger_shoulder(hold, shelf, target, pose, model, cell, *, planner):
    from sapien.physx import PhysxRigidDynamicComponent

    from cherry_body_support29 import screen_body_support
    from full_shelf_recovery_probe import matrix
    from shared_exit import SharedExitCheck
    from shelf_arm_frames import ShelfArmFrames

    frame = matrix(shelf)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    family = []
    for dx, dy in ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001)):
        hypothesis = pose.copy()
        hypothesis[:2, 3] += [dx, dy]
        family.append(hypothesis)
    geometry = screen_body_support(checker, pose, family, model, raised_palm=True,
                                   station_start=checker.start.copy())
    axis = righting_axis(pose)
    support = ideal_support_set(pose, collision_support_points(checker.scene))
    body = target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
    gravity = frame[:3, :3].T @ np.asarray(hold.env.scene.px.get_config().gravity, dtype=float)
    weight = float(body.get_mass()) * gravity
    weights = [gravity_against_righting(pose[:3, 3] + frac * model.z[-1] * pose[:3, 2],
                                      weight, support, axis) for frac in (.4, .5, .6)]
    geometry["wrench_audit_only"] = dict(mass_kg=float(body.get_mass()), weight_shelf_n=weight.tolist())
    geometry["modeled_gravity_moment_nm"] = [float(x.max()) for x in weights]
    for row in geometry["candidates"]:
        row["optimistic_normal_moment_upper_nm"] = 1.5 * row["predicted_lever_m"]
        for branch in row["branches"]:
            measured = branch.get("nominal_touch", {}).get("witnesses", [])
            if measured:
                branch["resolved_normal_moment_upper_nm"] = 1.5 * min(
                    hit["minimum_righting_lever_m"] for hit in measured)
    return geometry


def screen_yaw_toward_aisle(checker, pose, closed, model, cell, *, deck_mesh):
    from itertools import product

    import trimesh

    from cola_supported_pivot import aisle_route, shelf_yaw_pose
    from short_bottle_supported import verified_flat_deck_witness

    limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    hull = collision_support_points(checker.scene)
    catalog = model.support_points(144)
    mesh = trimesh.load(deck_mesh, force="scene").to_mesh()
    witness, _ = verified_flat_deck_witness(mesh, cell)
    height = float(model.z[-1])
    direction = -1. if pose[0, 2] > 0. else 1.
    result = dict(status="aisle_yaw_geometry_incomplete", robot_commands=0, trials=[])

    def shoulder_clearance(p):
        return float(cell.front - (p[1, 3] + .9 * height * p[1, 2]))

    def check_arm(path, evidence):
        try:
            arm = evidence["arm"] = roll_arm_path(checker, pose, np.asarray(path), closed, hull, limits,
                                                  transport=True, samples_per_segment=2, local_ik=True)
            if arm["status"] == "roll_arm_geometry_checked":
                route = np.asarray(arm["arm_path_rad"])
                require_arm_frames(checker, route[0], route[1:], evidence)
                return True
        except Rejected as exc:
            evidence["arm_rejection"] = str(exc)
        return False

    for inward, outset in product((0., -12., -24.), (0., 4.)):
        trial = dict(inboard_mm=-inward, outward_mm=outset, reachable_yaw_deg=0., samples=0)
        result["trials"].append(trial)
        staged = np.array([shelf_yaw_pose(pose, height, inward * t, 0., outset * t)
                           for t in np.linspace(0., 1., 1 + int(max(abs(inward), outset)))])
        plan = trial["initial_slide"] = {}
        gate = partial(check_payload_path, checker, pose, surface=hull, limits=limits, independently_check=catalog,
                       take_witness=True, deck_faces_only=True, flat_mesh_witness=witness,
                       deck_plane_uncertainty=True)
        if not gate(staged, report=plan):
            continue
        path = [*staged]
        for angle in np.arange(.5, 45.5, .5):
            move = shelf_yaw_pose(pose, height, inward, 2. * direction * angle, outset)
            check = {}
            if not gate([move], report=check):
                trial["first_blocked_turn"] = dict(angle_deg=float(angle), **check)
                break
            path.append(move)
            trial["samples"] += check["payload_hypotheses_checked"]
            trial["reachable_yaw_deg"] = float(angle)
            trial["shoulder_aisle_clearance_m"] = shoulder_clearance(move)
            if trial["shoulder_aisle_clearance_m"] >= .012:
                if check_arm(path, trial):
                    return dict(result, status="aisle_yaw_arm_geometry_checked",
                                terminal_shelf_pose=move.tolist())
                break
    combined = result["coupled_search"] = {}

    def at(node):
        x, yaw, depth = node
        return shelf_yaw_pose(pose, height, -x, direction * yaw, depth)

    def clear(node):
        info = {}
        p = at(node)
        if check_payload_path(checker, pose, [p], hull, limits, info, independently_check=catalog,
                              deck_faces_only=True, flat_mesh_witness=witness, deck_plane_uncertainty=True):
            return None
        return info["reason"]

    nodes = aisle_route(clear, combined, max_outward_mm=12,
                        goal_test=lambda node: shoulder_clearance(at(node)) >= .012, clearance_budget=1800)
    if nodes is not None:
        replay = np.array([at(node) for node in nodes])
        if check_arm(replay, combined):
            return dict(result, status="aisle_yaw_arm_geometry_checked", terminal_shelf_pose=replay[-1].tolist())
    return result
