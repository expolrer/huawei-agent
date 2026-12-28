"""Validate an open wrist pivot about the observed support point."""

import argparse
from collections import deque
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import contact_depths
from dataset_station import capture
from full_shelf_active_view import entity_names
from full_shelf_contact_release import scene_contacts
from full_shelf_recovery_probe import matrix
from full_shelf_supported_pivot import execute_checked, test_pivot
from full_shelf_temporal_track import observe_with_prior
from full_shelf_visual_probe import run, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck


def rotate_about_point(palm, anchor, rotation):
    goal = palm.copy()
    goal[:3, :3] = rotation @ palm[:3, :3]
    goal[:3, 3] = anchor + rotation @ (palm[:3, 3] - anchor)
    return goal


def slow_segments(start, nodes, dt):
    path = []
    for end in nodes:
        delta = float(np.max(abs(end - start)))
        n = max(3, int(np.ceil(max(1.875 * delta / .088, np.sqrt(5.78 * delta / .248)) / dt)))
        t = np.arange(1, n + 1, dtype=float) / n
        path.extend(start + (t**3 * (10. + t * (-15. + 6. * t)))[:, None] * (end - start))
        start = end
    return np.asarray(path)


def paced_support_spline(start, nodes, dt, *, local_timing=False):
    from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

    qs = np.vstack((start, nodes))
    segment = np.max(abs(np.diff(qs, axis=0)), axis=1)
    keep = np.r_[True, segment > 1e-8]
    qs = qs[keep]
    if len(qs) < 2 or not np.isfinite(qs).all() or not np.isfinite(dt) or dt <= 0.:
        raise Rejected("support spline requires finite nonzero motion")
    steps = np.diff(qs, axis=0)
    longest = np.max(abs(steps), axis=1)
    euclidean = np.linalg.norm(steps, axis=1)
    best = None

    def evaluate(intervals, shape):
        nonlocal best
        s = np.r_[0., np.cumsum(intervals)]
        derivative = PchipInterpolator(s, qs, axis=0).derivative()(s)
        derivative[[0, -1]] = 0.
        spline = CubicHermiteSpline(s, qs, shape * derivative, axis=0)
        a, b, c, _ = spline.c
        extent = intervals[:, None]
        stationary = np.zeros_like(a)
        np.divide(-b, 3. * a, out=stationary, where=abs(a) > 1e-12)
        stationary = np.clip(stationary, 0., extent)
        v_peak = np.max(abs(np.stack((c, (3. * a * extent + 2. * b) * extent + c,
                                      (3. * a * stationary + 2. * b) * stationary + c))), axis=(0, 2))
        a_peak = np.max(abs(np.stack((2. * b, 6. * a * extent + 2. * b))), axis=(0, 2))
        load = np.maximum(v_peak / .088, np.sqrt(a_peak / .248))
        seconds = s[-1] * load.max()
        if best is None or seconds < best[0]:
            best = seconds, s[-1], spline, intervals.copy(), shape
        return load

    for blend in (0., .25, .5, .75, 1.):
        intervals = (1. - blend) * longest + blend * euclidean
        for shape in (1., .985, 1.015, .97, 1.03):
            evaluate(intervals, shape)
    if local_timing:
        base, shape = best[3:]
        for exponent in (.18, .32):
            intervals = base.copy()
            for _ in range(35):
                load = evaluate(intervals, shape)
                scale = load / np.average(load, weights=intervals)
                proposal = intervals * np.clip(scale**exponent, .90, 1.10)
                intervals = np.clip(proposal * base.sum() / proposal.sum(), .55 * base, 1.8 * base)
    seconds, end, spline = best[:3]
    # Leave some of the certified speed window available for live pose corrections.
    count = max(3, int(np.ceil(seconds / (dt * (.90 if local_timing else 1.)))))
    return spline(np.linspace(0., end, count + 1)[1:])


def contact_bracket_midpoint(samples, inset):
    ordered = sorted(samples)
    midpoints = [(a + b) / 2. for a, b in zip(ordered, ordered[1:])
                 if b - a > .00003 and samples[a] == -1 and samples[b] == 1]
    return min(midpoints, key=lambda offset: abs(offset - inset), default=None)


def adaptive_support_nodes(checker, pose, seed, mask, pose_at, outward, pair, *, fractions=(.25, .50, .75, 1.),
                           max_outward_m=0., max_branch_bisections=0, terminal_relief_m=None, exact_pose=False,
                           refine_contact_gaps=False, refine_contact_depths=False, support_headroom_m=0.,
                           pin_terminal=False, max_inward_m=.0032):
    import mplib

    if not 0. <= max_outward_m <= .009:
        raise ValueError("support search outward relief exceeds nine millimetres")
    if not 0. <= max_inward_m <= .0032:
        raise ValueError("support search inward limit is outside the reviewed window")
    if not 0 <= max_branch_bisections <= 3:
        raise ValueError("supported wrist subdivision must be bounded")
    if terminal_relief_m is not None and not 0. <= terminal_relief_m <= max_outward_m:
        raise ValueError("verified terminal relief is outside the support search window")
    if pin_terminal and terminal_relief_m is None:
        raise ValueError("pinned terminal requires a checked relief")
    if not 0. <= support_headroom_m <= .000035:
        raise ValueError("keyframe contact reserve is outside the reviewed window")
    variants = []
    for shift in (0, 1, -1):
        alternative = pose.copy()
        alternative[0, 3] += shift * .001
        checker.place(alternative, seed)
        initial = contact_depths(checker.world)
        if set(initial) != {pair} or initial[pair] > .0006:
            raise Rejected("adaptive pitch requires shallow support in all three RGB-D hypotheses")
        variants.append((alternative, initial[pair]))
    acm = checker.world.get_allowed_collision_matrix()
    previous, inset = seed.copy(), 0.
    nodes, records = [], []
    joints = checker.indices
    pending = deque((float(u), 0) for u in fractions)
    last_u = 0.
    while pending:
        u, depth_level = pending.popleft()
        target = pose_at(u)
        headroom = support_headroom_m if u < 1. else 0.
        relief_direction = outward(u) if callable(outward) else outward
        quat = Rotation.from_matrix(target[:3, :3]).as_quat()[[3, 0, 1, 2]]
        best = None
        rejected = dict(ik=0, branch=0, support=0)
        smallest_jump = None
        empty_support_rejections = 0
        support_only_rejections = 0
        rejected_contact = None
        offsets = ((0., -.00035, .00035, -.0007, .0007, -.0011, .0011, -.0016, .0016, -.0022)
                   if max_outward_m else (0., .0004, -.0004, .0008, .0012))
        if exact_pose:
            offsets = (0.,)
        pinned = u == 1. and pin_terminal
        if u == 1. and terminal_relief_m is not None:
            correction = -terminal_relief_m - inset
            offsets = (correction,) if pinned else (correction, *offsets)
        queue = deque(offsets)
        contact_samples, refined = {}, 0
        while queue or (refine_contact_depths and not (exact_pose or pinned) and best is None and refined < 8):
            if queue:
                shift = queue.popleft()
            else:
                midpoint = contact_bracket_midpoint(contact_samples, inset)
                if midpoint is None:
                    break
                shift = midpoint - inset
                refined += 1
            candidate = inset + shift
            if not -max_outward_m <= candidate <= max_inward_m:
                continue
            checker.place(pose, seed)
            acm.set_entry(*pair, True)
            try:
                status, q = checker.pp.IK(mplib.Pose(p=target[:3, 3] - candidate * relief_direction, q=quat),
                                           previous.copy(), mask, n_init_qpos=8, return_closest=True)
            finally:
                acm.set_entry(*pair, False)
            if status != "Success":
                rejected["ik"] += 1
                continue
            jump = float(np.max(abs(q[joints] - previous[joints])))
            if jump > .07:
                smallest_jump = jump if smallest_jump is None else min(jump, smallest_jump)
                rejected["branch"] += 1
                continue
            errors = []
            shallow, deep, other = False, False, False
            for variant, depth in variants:
                checker.place(variant, q)
                contact = contact_depths(checker.world)
                limit = min(.00065, depth + .00008) - headroom
                if set(contact) != {pair} or not .000035 <= contact[pair] <= limit:
                    rejected["support"] += 1
                    empty_support_rejections += not contact
                    support_only_rejections += set(contact) <= {pair}
                    rejected_contact = [dict(pair=key, depth_m=value) for key, value in contact.items()]
                    if not refine_contact_depths:
                        break
                    other |= bool(set(contact) - {pair})
                    shallow |= contact.get(pair, 0.) < .000035
                    deep |= contact.get(pair, 0.) > limit
                else:
                    errors.append(abs(depth - contact[pair]))
            if refine_contact_depths:
                contact_samples[candidate] = int(deep) - int(shallow) if not other and shallow != deep else None
            if len(errors) == len(variants):
                cost = max(errors) + .1 * abs(shift)
                if best is None or cost < best[0]:
                    best = cost, candidate, q
        if best is None:
            loss_only = (refine_contact_gaps and empty_support_rejections > 0
                         and rejected["support"] == support_only_rejections)
            if ((rejected["branch"] > rejected["support"] or loss_only) and depth_level < max_branch_bisections
                    and u - last_u > .002):
                records.append(dict(fraction=u, subdivided=True, min_joint_jump_rad=smallest_jump,
                                    rejected=rejected, due_to_contact_gap=bool(loss_only)))
                pending.appendleft((u, depth_level + 1))
                pending.appendleft(((last_u + u) / 2., depth_level + 1))
                continue
            records.append(dict(fraction=u, reason="no continuous IK preserving measured palm support",
                                rejected=rejected, last_contacts=rejected_contact,
                                min_joint_jump_rad=smallest_jump, empty_support_rejections=empty_support_rejections,
                                support_only_rejections=support_only_rejections, contact_depth_refinements=refined,
                                contact_gap_samples=sorted(contact_samples.items())))
            break
        score, inset, previous = best
        nodes.append(previous[joints].copy())
        records.append(dict(fraction=u, inset_m=inset, contact_cost_m=score, contact_depth_refinements=refined,
                            support_headroom_m=headroom))
        last_u = u
    return nodes, records


def checked_pitch(checker, pose, model, dt, *, short=False, compensate_contact=False, adaptive=False):
    import mplib

    pp, world = checker.pp, checker.world
    seed = checker.start.copy()
    start = seed[checker.indices]
    pp.pinocchio_model.compute_forward_kinematics(seed)
    palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    plan_pose = checker.scene.plan_from_slot @ pose
    axis, root = plan_pose[:3, 2], plan_pose[:3, 3]
    h = float((palm[:3, 3] - root) @ axis)
    center = root + h * axis
    outward = palm[:3, 3] - center
    length = np.linalg.norm(outward)
    if not .045 < h < model.z[-1] - .025 or length < .01:
        raise Rejected("no supported wrist anchor in the observed bottle body")
    outward /= length
    anchor = center + np.interp(h, model.z, model.radius) * outward
    up = checker.scene.plan_from_slot[:3, 2]
    before_pitch = float(up @ palm[:3, 2])
    pair = tuple(sorted((checker.label, "gripper_link")))
    mask = np.ones(len(seed), dtype=bool)
    mask[checker.indices] = False
    output = dict(status="wrist_pivot_rejected", candidates=[], optical_vertical_component=before_pitch)
    angles = (4., -4., 3., -3., 2., -2.) if short else (-6., 6., -10., 10.)
    radial_insets = (.0004, .0008, .0012) if compensate_contact else (0.,)
    for degrees, inset in product(angles, radial_insets):
        wrist_axis = palm[:3, 1]
        delta = Rotation.from_rotvec(np.deg2rad(degrees) * wrist_axis)
        endpoint = rotate_about_point(palm, anchor, delta.as_matrix())
        gained = abs(before_pitch) - abs(up @ endpoint[:3, 2])
        if gained < (.015 if short else .04):
            continue
        checker.place(pose, seed)
        if pair not in contact_depths(world):
            raise Rejected("visual support contact must exist before wrist interpolation")
        acm = world.get_allowed_collision_matrix()
        row = dict(pitch_delta_deg=degrees, approach_gain=float(gained), radial_inset_m=inset, hypotheses=[])
        output["candidates"].append(row)
        nodes = []
        if adaptive:
            def pose_at(u):
                return rotate_about_point(palm, anchor, Rotation.from_rotvec(u * delta.as_rotvec()).as_matrix())

            nodes, row["contact_keyframes"] = adaptive_support_nodes(checker, pose, seed, mask, pose_at, outward, pair)
        else:
            cursor = seed.copy()
            acm.set_entry(*pair, True)
            try:
                for u in (.25, .50, .75, 1.):
                    target = rotate_about_point(palm, anchor, Rotation.from_rotvec(u * delta.as_rotvec()).as_matrix())
                    target[:3, 3] -= u * inset * outward
                    quat = Rotation.from_matrix(target[:3, :3]).as_quat()[[3, 0, 1, 2]]
                    state, q = pp.IK(mplib.Pose(p=target[:3, 3], q=quat), cursor.copy(), mask,
                                     n_init_qpos=10, return_closest=True)
                    if state != "Success" or np.max(abs(q[checker.indices] - cursor[checker.indices])) > .07:
                        row["reason"] = "no consecutive IK solution on the same wrist branch"
                        break
                    nodes.append(q[checker.indices].copy())
                    cursor = q
            finally:
                acm.set_entry(*pair, False)
        if len(nodes) != 4:
            continue
        path = slow_segments(start, nodes, dt)
        if len(path) > 160:
            row["reason"] = "wrist pivot exceeds slow-motion budget"
            continue
        preceding = np.vstack((start, path[:-1]))
        samples = np.stack(((preceding + path) * .5, path), axis=1).reshape(-1, 7)
        for shift in (0, 1, -1):
            alternative = pose.copy()
            alternative[0, 3] += shift * .001
            checker.place(alternative, seed)
            initial = contact_depths(world)
            row["hypotheses"].append(dict(shift_mm=shift, start_depth_m=initial.get(pair), checked=0))
            check = row["hypotheses"][-1]
            if set(initial) != {pair} or initial[pair] > .0006:
                break
            for step, q in enumerate(samples):
                world.set_qpos_all(q)
                contacts = contact_depths(world)
                if set(contacts) != {pair} or contacts[pair] > min(.00065, initial[pair] + .00008):
                    check["first_rejection"] = [dict(pair=p, depth_m=d) for p, d in contacts.items()]
                    check["first_rejection_step"] = step
                    break
                check["checked"] += 1
            if check["checked"] != len(samples):
                break
        if len(row["hypotheses"]) == 3 and row["hypotheses"][-1]["checked"] == len(samples):
            return dict(output, status="wrist_pivot_checked", arm_path=path.tolist())
    return output


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, short=False,
          compensate_contact=False, adaptive=False, supported_steps=1, wrist_depth=False, wrist_recenter=False,
          wrist_axial=False):
    prior = test_pivot(hold, shelf, target, before, settled, nominal, search, model, out,
                       planner=planner, execute=True, max_corrections=14, precise_righting=True)
    result = dict(status=prior["status"], prior=prior, independent_standing=False, closure_commands=0)
    if prior["status"] != "visual_upright_candidate_requires_supported_release":
        return result
    if not any("gripper_link" in pair and entity_names(target).intersection(pair)
               for pair in scene_contacts(hold.env)):
        return dict(result, status="no_measured_palm_support")
    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    last_pose = prior["steps"][-1]["observation"]["catalog_pose"]
    obs = hold.env.get_obs()
    evidence, _, _ = observe_with_prior(before, sensor_views(obs, inverse), nominal, search, model, last_pose)
    if "catalog_pose" not in evidence:
        return dict(result, status="no_verified_wrist_anchor", observation=evidence)
    actions = []
    result["wrist_steps"] = actions
    stock = hold.env.actors["products"]
    original = {key: matrix(item)[:3, 3] for key, item in stock.items() if item is not target}
    for step in range(supported_steps):
        row = dict(step=step + 1)
        actions.append(row)
        if not any("gripper_link" in pair and entity_names(target).intersection(pair)
                   for pair in scene_contacts(hold.env)):
            return dict(result, status="no_measured_palm_support")
        checker = SharedExitCheck(hold.env, target, frame, planner)
        try:
            plan = checked_pitch(checker, visual_matrix(evidence["catalog_pose"]), model,
                                 float(hold.env.control_timestep), short=short,
                                 compensate_contact=compensate_contact, adaptive=adaptive)
        except Rejected as exc:
            row["reason"] = str(exc)
            return dict(result, status="wrist_pivot_rejected", reason=str(exc))
        row["plan"] = plan
        result.update(status=plan["status"], wrist_plan=plan)
        if plan["status"] != "wrist_pivot_checked":
            break
        actual = execute_checked(hold, shelf, target, np.asarray(plan["arm_path"]))
        after = hold.env.get_obs()
        capture(after, out / f"after_supported_wrist_{step + 1:02}.npz", include_right_head=True)
        evidence, _, points = observe_with_prior(before, sensor_views(after, inverse), nominal, search, model,
                                                 evidence["catalog_pose"])
        shift = max(float(np.linalg.norm(matrix(stock[key])[:3, 3] - xy)) for key, xy in original.items())
        row.update(execution=actual, observation=evidence, cumulative_neighbor_displacement_m=shift)
        result.update(status=actual["status"], wrist_execution=actual, fresh_observation=evidence)
        if actual["status"] != "supported_pivot_executed":
            break
        if shift > .0015:
            return dict(result, status="cumulative_neighbor_shift_guard")
        if "catalog_pose" not in evidence:
            return dict(result, status="fresh_pose_not_verified")
    if supported_steps > 1 and result["status"] == "supported_pivot_executed" and points is not None:
        from full_shelf_supported_transfer import screen_grasps

        result["regrasp"] = screen_grasps(hold, shelf, target, evidence["catalog_pose"], points, nominal,
                                          model, planner, diagnose=True, check_approach=True,
                                          approach_mode=("wrist_axial" if wrist_axial else
                                                         ("wrist_depth" if wrist_depth else "wrist")),
                                          recenter=wrist_recenter)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "calibration", "out", "planner", "published-shelf", "aligned-stations"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--aligned-stations-sha256", required=True)
    p.add_argument("--short", action="store_true")
    p.add_argument("--compensate-contact", action="store_true")
    p.add_argument("--adaptive-contact", action="store_true")
    p.add_argument("--supported-steps", type=int, choices=(1, 2, 3, 4, 5), default=1)
    p.add_argument("--wrist-depth", action="store_true")
    p.add_argument("--wrist-recenter", action="store_true")
    p.add_argument("--wrist-axial", action="store_true")
    a = p.parse_args()
    run(a.assets.resolve(strict=True), a.calibration.resolve(strict=True), a.out.resolve(),
        "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(probe, planner=a.planner.resolve(strict=True), short=a.short,
                     compensate_contact=a.compensate_contact, adaptive=a.adaptive_contact,
                     supported_steps=a.supported_steps, wrist_depth=a.wrist_depth, wrist_recenter=a.wrist_recenter,
                     wrist_axial=a.wrist_axial),
        published_shelf=a.published_shelf,
        aligned_stations=(a.aligned_stations.resolve(strict=True), a.aligned_stations_sha256))
