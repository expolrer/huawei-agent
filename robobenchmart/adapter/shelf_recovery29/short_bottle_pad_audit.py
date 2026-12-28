"""Compare the same detached finger-contact query through an archived carry."""

import numpy as np

from carry_check import FINGERS
from recovery import Rejected


def read_pads(checker, pose, q, *, limit):
    from mplib.collision_detection.fcl import CollisionRequest

    checker.place(pose, q)
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(q)
    palm_from_plan = fk.get_link_pose(checker.pp.move_group_link_id).inv().to_transformation_matrix()
    pads, other = {}, []
    for collision in checker.world.check_collision(CollisionRequest(num_max_contacts=limit, enable_contact=True)):
        pair = {collision.link_name1, collision.link_name2}
        finger = next((f for f in FINGERS if pair == {f, checker.label}), None)
        contacts = collision.res.get_contacts()
        if finger is None:
            other.append(sorted(pair))
            continue
        depths = [float(c.penetration_depth) for c in contacts]
        local = [float((palm_from_plan[:3, :3] @ c.pos + palm_from_plan[:3, 3])[2]) for c in contacts]
        if not depths or not np.isfinite(depths + local).all() or min(depths) < 0.:
            raise Rejected("invalid collision contacts in finger readback")
        row = pads.setdefault(finger, dict(count=0, inner_contacts=0, maximum_penetration_m=0.))
        row["count"] += len(depths)
        row["inner_contacts"] += sum(-.024 <= pos <= .026 for pos in local)
        row["maximum_penetration_m"] = max(row["maximum_penetration_m"], max(depths))
    both = all(pads.get(f, {}).get("inner_contacts", 0) and pads[f]["maximum_penetration_m"] <= .003 for f in FINGERS)
    return dict(pads=pads, nonpad_contacts=other, checked_bilateral=bool(both))


def archived_pad_check(checker, fitted, closed, carry, landed):
    fk = checker.pp.pinocchio_model
    turn = checker.scene.plan_from_slot

    def object_at(q):
        fk.compute_forward_kinematics(q)
        tip = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
        return np.linalg.solve(turn, tip @ tip_to_object)

    fk.compute_forward_kinematics(closed)
    start = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    tip_to_object = np.linalg.solve(start, turn @ fitted)
    prefix = carry["prefix_arm_paths_rad"]
    states = [("grasp", closed, fitted)]
    for name, joints in (
            ("lift", prefix[0][-1]), ("aisle_righted", prefix[-1][-1]),
            ("hover", carry["arm_path_rad"][-1]), ("ground", landed["lowering_arm_rad"][-1])):
        q = closed.copy()
        q[checker.indices] = joints
        states.append((name, q, object_at(q)))
    result = dict(status="archived_pad_contacts_audited", robot_commands=0, stages={})
    for name, q, pose in states:
        entries = []
        for width in (0., .00025, .0005, .00075, .001, .00125):
            state = q.copy()
            state[checker.jaws] -= width
            shifts = ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001)) if name == "ground" else ((0., 0.),)
            for dx, dy in shifts:
                guess = pose.copy()
                guess[:2, 3] += [dx, dy]
                samples = {str(n): read_pads(checker, guess, state, limit=n) for n in (16, 32)}
                entries.append(dict(per_jaw_reduction_m=width, payload_delta_m=[dx, dy], contacts=samples))
        result["stages"][name] = entries
    return result


def check_narrower_carry(checker, fitted, closed, carry, step_m):
    """Recheck the previously planned route with the same jaw width as set-down."""
    from carry_check import contact_depths, verify_sweep
    from payload_geometry import support_only
    from shelf_arm_frames import require_arm_frames

    if not 0. < step_m <= .0005:
        raise ValueError("jaw refinement exceeds the checked narrow range")
    report = dict(status="jaw_refinement_rejected", per_jaw_reduction_m=step_m, carry_stages=[])
    for fraction in (0., .5, 1.):
        trial = closed.copy()
        trial[checker.jaws] -= fraction * step_m
        contacts = read_pads(checker, fitted, trial, limit=32)
        if not contacts["checked_bilateral"] or contacts["nonpad_contacts"]:
            return dict(report, reason="closing refinement introduces a conflict", rejected_contacts=contacts)
    narrowed = closed.copy()
    narrowed[checker.jaws] -= step_m
    original_support = checker.scene.contacts(fitted)
    try:
        if not support_only(original_support):
            raise Rejected("narrowed carry starts with unexpected payload contacts")
        checker.place(fitted, narrowed, attach=True)
        initial = contact_depths(checker.world)
        caps = {tuple(sorted((checker.label, row["obstacle"]))): row["depth_m"] + .0001
                for row in original_support}
        if any(pair not in caps or depth > caps[pair] for pair, depth in initial.items()):
            raise Rejected("narrowed carry starts with non-support contacts")
        cursor = narrowed[checker.indices]
        paths = list(zip(carry["completed_prefix"], carry["prefix_arm_paths_rad"], strict=True))
        paths.append(("return_to_hover", carry["arm_path_rad"]))
        for name, points in paths:
            evidence = dict(stage=name)
            report["carry_stages"].append(evidence)
            path = np.asarray(points, dtype=float)
            require_arm_frames(checker, cursor, path, evidence)
            verify_sweep(checker.world, cursor, path, initial if name == "lift" else {}, evidence=evidence)
            cursor = path[-1]
    except Rejected as exc:
        return dict(report, reason=str(exc))
    return dict(report, status="narrowed_carry_geometry_checked", closed_jaws_m=narrowed[checker.jaws].tolist())
