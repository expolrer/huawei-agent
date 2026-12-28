"""Replan an open-finger push from the measured near-wrist can-end plane."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import contact_depths
from cherry_axial_pusher29 import ContactGateRejected, first_touches
from cherry_dense_connector29 import JointEdgeValidator, bidirectional_joint_path, edge_samples
from close_refit import depth_points
from dataset_station import as_array
from full_shelf_recipe_close96 import solve_palm_translation
from paired_cherry_end_fit import measure_end
from radial_pose import axes
from recovery import Rejected


def measured_cap(points, camera, pose, height, radius, side):
    axis, origin = pose[:3, 2], pose[:3, 3]
    measured = measure_end(points, camera, origin, axis, height, radius, side, plane=True)
    shift = measured["plane"]["axial_intercept_m"]
    basis = np.asarray(axes(axis))
    normal = axis - np.asarray(measured["plane"]["slopes"]) @ basis
    normal /= np.linalg.norm(normal)
    if abs(shift) > .001 or normal @ axis < np.cos(np.deg2rad(2.)):
        raise Rejected("fresh end plane is outside the previously checked motion envelope")
    center = origin + ((height if side > 0 else 0.) + shift) * axis
    delta = points - center
    signed_height = delta @ normal
    lateral = delta - signed_height[:, None] * normal
    selected = (np.abs(signed_height) <= .0012) & (np.linalg.norm(lateral, axis=1) <= .70 * radius)
    if np.count_nonzero(selected) < 12:
        raise Rejected("fewer than 12 depth points support the inner contact disk")
    return center, normal * side, center + lateral[selected], measured


def tap_proposals(tip, forward, face, normal, support, radius):
    if forward @ normal > -.55:
        raise Rejected("the measured fingertip does not face the observed end")
    for normal_weight in (1., .65, .35):
        direction = (1. - normal_weight) * forward - normal_weight * normal
        direction /= np.linalg.norm(direction)
        travel = float((face - tip) @ normal / (direction @ normal))
        if not .002 <= travel <= .017:
            continue
        intercept = tip + travel * direction
        offsets = support - intercept
        near = np.linalg.norm(offsets, axis=1)
        within_disk = np.linalg.norm(support - face, axis=1) <= .65 * radius
        if np.linalg.norm(intercept - face) <= .60 * radius and np.min(near) <= .005:
            yield dict(direction=direction, tangent=np.zeros(3), travel=travel, weight=normal_weight,
                       aim=intercept, surface_distance_m=float(np.min(near)))
        candidates = support[within_disk & (near <= .008)]
        if len(candidates):
            index = np.argmin(np.linalg.norm(candidates - (.6 * intercept + .4 * face), axis=1))
            aim = candidates[index]
            tangent = aim - intercept
            if np.linalg.norm(tangent) >= .00025:
                yield dict(direction=direction, tangent=tangent, travel=travel, weight=normal_weight,
                           aim=aim, surface_distance_m=0.)


def translated_prefix(checker, q0, displacement, limits, step):
    q = q0.copy()
    count = int(np.ceil(np.linalg.norm(displacement) / step))
    for _ in range(count):
        checker.start = q
        delta = solve_palm_translation(checker, displacement / count, joint_step_max=.01)
        q = q.copy()
        q[checker.indices] += delta
        arm = q[checker.indices]
        if np.any((arm < limits[:, 0]) | (arm > limits[:, 1])):
            raise Rejected("visual touch translation exceeds the arm joint limits")
        yield q


def aisle_wrist_proposals(tip, axes_shelf, face, normal, support, radius):
    inner = support[np.linalg.norm(support - face, axis=1) <= .70 * radius]
    if len(inner) < 2:
        raise Rejected("no measured inner-end points for the aisle approach")
    front = inner[np.argmin(inner[:, 1])]
    offset = np.linalg.norm(inner - front, axis=1)
    alternatives = inner[(offset >= .0025) & (offset <= .010)]
    second = alternatives[np.argmin(alternatives[:, 1])] if len(alternatives) else None
    choices = [(front, .70, 0.), (front, 1., 0.), (front, .85, -10.), (front, .85, 10.)]
    if second is not None:
        choices.extend(((second, .70, 0.), (second, 1., 0.)))
    forward = axes_shelf[:, 2]
    retreat = tip + [0., -.005, 0.]
    for aim, weight, roll in choices:
        direction = (1. - weight) * forward - weight * normal
        direction /= np.linalg.norm(direction)
        cross = np.cross(forward, direction)
        scale = np.linalg.norm(cross)
        if scale <= 1e-9:
            align = np.eye(3)
        else:
            angle = np.arctan2(scale, forward @ direction)
            align = Rotation.from_rotvec(angle * cross / scale).as_matrix()
        orientation = Rotation.from_rotvec(np.deg2rad(roll) * direction).as_matrix() @ align @ axes_shelf
        travel = .014
        precontact = aim - travel * direction
        if np.linalg.norm(precontact - retreat) <= .022:
            yield dict(direction=direction, travel=travel, aim=aim, weight=weight, wrist_roll_deg=roll,
                       retreat_tip=retreat, precontact_tip=precontact, orientation=orientation)


def measured_center_targets(face, support, radius):
    delta = support - face
    valid = (np.linalg.norm(delta, axis=1) <= .50 * radius) & (delta[:, 2] >= -.012) & (delta[:, 2] <= .009)
    points = support[valid]
    targets = []
    for i in np.argsort(points[:, 1]):
        point = points[i]
        if all(np.linalg.norm(point - previous) >= .0045 for previous in targets):
            targets.append(point)
            if len(targets) == 3:
                break
    return targets


def oblique_wrist_proposals(tip, axes_shelf, face, normal, support, radius, *, refined=False, centered=False):
    inner = support[np.linalg.norm(support - face, axis=1) <= .70 * radius]
    if len(inner) < 2:
        raise Rejected("no measured inner-end points for oblique wrist targets")
    front = inner[np.argmin(inner[:, 1])]
    distance = np.linalg.norm(inner - front, axis=1)
    other = inner[(distance >= .0025) & (distance <= .010)]
    aims = [front]
    if len(other):
        aims.append(other[np.argmin(other[:, 1])])
    forward = axes_shelf[:, 2]
    retreat = tip + [0., -.005, 0.]
    options = (((35., 15., .35), (35., 20., .35), (35., 25., .35), (35., 20., .50)) if refined else
               ((35., -15., .35), (35., 15., .35), (35., 0., .65),
                (40., -15., .35), (30., -15., .35), (35., -25., .65)))
    if centered:
        aims = measured_center_targets(face, support, radius)
        if not aims:
            raise Rejected("no measured central face targets in the shelf clearance band")
        options = ((35., 15., .35), (40., 15., .35), (35., 5., .65), (40., 0., .65))
    for yaw, roll, normal_fraction in options:
        # The palm stays oblique to preserve reach; the drive direction need not match it.
        wrist_forward = Rotation.from_euler("z", -yaw if normal[0] > 0. else yaw, degrees=True).apply(-normal)
        cross = np.cross(forward, wrist_forward)
        scale = np.linalg.norm(cross)
        angle = np.arctan2(scale, forward @ wrist_forward)
        align = Rotation.from_rotvec(angle * cross / max(scale, 1e-12)).as_matrix()
        orientation = Rotation.from_rotvec(np.deg2rad(roll) * wrist_forward).as_matrix() @ align @ axes_shelf
        direction = (1. - normal_fraction) * wrist_forward - normal_fraction * normal
        direction /= np.linalg.norm(direction)
        for aim in aims:
            travel = .012
            precontact = aim - travel * direction
            if np.linalg.norm(precontact - retreat) <= .025:
                yield dict(direction=direction, travel=travel, aim=aim, wrist_yaw_deg=yaw, wrist_roll_deg=roll,
                           normal_fraction=normal_fraction, retreat_tip=retreat, precontact_tip=precontact,
                           orientation=orientation)


def palm_matrix(checker, q):
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(q)
    return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()


def tip_pose_segment(checker, q0, tip_goal, rotation_goal, tip_local, limits):
    """Interpolate the work fingertip and its rotation, not the wrist center."""
    start = palm_matrix(checker, q0)
    axes_start = start[:3, :3]
    tip_start = axes_start @ tip_local + start[:3, 3]
    rot = Rotation.from_matrix(rotation_goal @ axes_start.T).as_rotvec()
    tip_delta = tip_goal - tip_start
    count = max(1, int(np.ceil(max(np.linalg.norm(tip_delta) / .00015,
                                   np.linalg.norm(rot) / np.deg2rad(.14)))))
    q = q0.copy()
    for fraction in np.arange(1, count + 1, dtype=float) / count:
        expected_axes = Rotation.from_rotvec(fraction * rot).as_matrix() @ axes_start
        expected_palm = tip_start + fraction * tip_delta - expected_axes @ tip_local
        actual = palm_matrix(checker, q)
        delta_xyz = expected_palm - actual[:3, 3]
        delta_rotation = Rotation.from_matrix(expected_axes @ actual[:3, :3].T).as_rotvec()
        if np.linalg.norm(delta_xyz) > .0006 or np.linalg.norm(delta_rotation) > np.deg2rad(.25):
            raise Rejected("local wrist rotation left its bounded tracking step")
        checker.start = q
        delta = solve_palm_translation(checker, delta_xyz, joint_step_max=.012, delta_rotation=delta_rotation)
        q = q.copy()
        q[checker.indices] += delta
        arm = q[checker.indices]
        if np.any((arm < limits[:, 0]) | (arm > limits[:, 1])):
            raise Rejected("aisle wrist rotation exceeds the arm joint limits")
        yield q


def check_stage_clear(checker, pose, path, label):
    for i, q in enumerate(path):
        checker.place(pose, q)
        contacts = contact_depths(checker.world)
        if contacts:
            pair, depth = max(contacts.items(), key=lambda item: item[1])
            raise Rejected(f"{label} sample {i + 1} touches {pair} at {depth * 1000:.2f} mm")


def stable_ik_goals(solutions, start, joints, limits):
    fixed = np.ones(len(start), dtype=bool)
    fixed[joints] = False
    ordered = []
    for q in np.atleast_2d(np.asarray(solutions, dtype=float)):
        if (q.shape != start.shape or not np.isfinite(q).all()
                or np.max(np.abs(q[fixed] - start[fixed]), initial=0.) > .0001
                or np.any((q[joints] < limits[:, 0]) | (q[joints] > limits[:, 1]))):
            continue
        ordered.append(q.copy())
    accepted = []
    for q in sorted(ordered, key=lambda q: np.linalg.norm(q[joints] - start[joints])):
        if all(np.max(np.abs(q[joints] - other[joints])) >= .035 for other in accepted):
            accepted.append(q)
    return accepted


def wrist_ik_goals(checker, initial, start, tip, orientation, tip_local, limits, entry, *, seeds=28):
    import mplib

    fixed = np.ones(len(start), dtype=bool)
    joints = checker.indices
    fixed[joints] = False
    checker.place(initial, start)
    pos = tip - orientation @ tip_local
    quat = Rotation.from_matrix(orientation).as_quat()[[3, 0, 1, 2]]
    log = StringIO()
    with redirect_stdout(log):
        status, solutions = checker.pp.IK(mplib.Pose(p=pos, q=quat), start.copy(), fixed,
                                           n_init_qpos=seeds, return_closest=False, verbose=True)
    entry["stand_off_ik"] = str(status)
    if status != "Success":
        entry["ik_collision_pairs"] = sorted({line for line in log.getvalue().splitlines()
                                              if line.startswith("Collision between")})[:20]
        raise Rejected("no fixed-joint IK branch reaches the rotated stand-off")
    goals = stable_ik_goals(solutions, start, joints, limits)
    entry["stand_off_branches"] = len(goals)
    return goals


def connected_wrist_branch(checker, initial, start, q, limits, record):
    joints = checker.indices
    checker.place(initial, start)

    def clear(arm):
        checker.world.set_qpos_all(arm)
        return not contact_depths(checker.world)

    valid = JointEdgeValidator(clear, max_queries=3200, seconds=22.)
    try:
        path = bidirectional_joint_path(start[joints], q[joints], limits, valid, seed=29 + record["branch"],
                                        max_iterations=170, stride=.10)
    finally:
        record.update(state_checks=valid.states, edge_checks=valid.edges, blocked_edges=valid.blocked_edges)
    arm = np.vstack([edge_samples(a, b) for a, b in zip(path[:-1], path[1:])])
    prefix = np.repeat(start[None], len(arm), axis=0)
    prefix[:, joints] = arm
    record.update(nodes_rad=path.tolist(), samples=len(prefix))
    return list(prefix)


def global_wrist_prefix(checker, initial, start, tip, orientation, tip_local, limits, entry):
    goals = wrist_ik_goals(checker, initial, start, tip, orientation, tip_local, limits, entry)
    joints = checker.indices
    attempts = entry["connectors"] = []
    for i, q in enumerate(goals[:2]):
        record = dict(branch=i, elbow_rad=float(q[joints[3]]))
        attempts.append(record)
        try:
            return connected_wrist_branch(checker, initial, start, q, limits, record)
        except Rejected as exc:
            record["reason"] = str(exc)
    raise Rejected("no checked nominal connector reaches a rotated stand-off branch")


def oblique_contact_prefix(checker, initial, start, tip, orientation, tip_local, limits, entry,
                           *, direction, travel, request, cap_geometry):
    goals = wrist_ik_goals(checker, initial, start, tip, orientation, tip_local, limits, entry)
    attempts = entry["contact_first_branches"] = []
    for i, goal in enumerate(goals[:2]):
        record = dict(branch=i, elbow_rad=float(goal[checker.indices[3]]))
        attempts.append(record)
        try:
            contact = list(translated_prefix(checker, goal, travel * direction, limits, .000075))
            record["nominal_first_touch"] = first_touches(checker, [initial], [goal, *contact],
                                                          "r_gripper_finger_link", direction, request,
                                                          cap_geometry=cap_geometry)[0]
            return connected_wrist_branch(checker, initial, start, goal, limits, record), contact
        except Rejected as exc:
            record["reason"] = str(exc)
            if isinstance(exc.__cause__, ContactGateRejected):
                record["contact_witness"] = exc.__cause__.witness
    raise Rejected("no reachable oblique branch passes the nominal contact and connector checks")


def screen_visual_touch(checker, initial, family, capture: Path, shelf_from_world, height, radius, side,
                        *, aisle_wrist=False, aisle_global_branch=False, oblique=False, refined=False,
                        centered=False, progress=None):
    from mplib.collision_detection.fcl import CollisionRequest

    with np.load(capture, allow_pickle=False) as data:
        points, _, camera = depth_points(data, "wrist", shelf_from_world, pixel_center=.5)
    face, normal, support, measurement = measured_cap(points, camera[:3, 3], initial, height, radius, side)
    fresh = initial.copy()
    fresh[:3, 3] += measurement["plane"]["axial_intercept_m"] * initial[:3, 2]
    poses = [*family, fresh]
    start = checker.start.copy()
    palm = palm_matrix(checker, start)
    transform = checker.scene.plan_from_slot
    palm_shelf = np.linalg.solve(transform, palm)
    tip_local = np.array([0., start[checker.jaws[1]] + .00685, .031])
    tip = palm_shelf[:3, :3] @ tip_local + palm_shelf[:3, 3]
    rotation = transform[:3, :3]
    joints = checker.b.agent.robot.get_active_joints()[4:]
    limits = np.stack([as_array(joints[i].get_limits())[0] for i in checker.indices])
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    result = dict(status="no_checked_visual_end_touch", plane=measurement, measured_end_points=len(support),
                  hypotheses=len(poses), retained_prior_hypotheses=len(family),
                  face_shelf_m=face.tolist(), outward_normal_shelf=normal.tolist(), tip_shelf_m=tip.tolist(),
                  candidates=[], contact_commands=0, aisle_wrist=aisle_wrist, aisle_global_branch=aisle_global_branch,
                  oblique=oblique, refined=refined, centered=centered)
    if oblique:
        proposals = oblique_wrist_proposals(tip, palm_shelf[:3, :3], face, normal, support, radius,
                                           refined=refined, centered=centered)
    elif aisle_wrist:
        proposals = aisle_wrist_proposals(tip, palm_shelf[:3, :3], face, normal, support, radius)
    else:
        proposals = tap_proposals(tip, palm_shelf[:3, 2], face, normal, support, radius)
    for proposal in proposals:
        entry = {name: value.tolist() if isinstance(value, np.ndarray) else value for name, value in proposal.items()}
        result["candidates"].append(entry)
        direction = rotation @ proposal["direction"]
        contact = None
        try:
            if aisle_wrist:
                def tip_in_plan(point):
                    return rotation @ point + transform[:3, 3]

                stage_samples = entry["stage_samples"] = {}
                retreat = list(tip_pose_segment(checker, start, tip_in_plan(proposal["retreat_tip"]),
                                               palm[:3, :3], tip_local, limits))
                stage_samples["retreat"] = len(retreat)
                check_stage_clear(checker, initial, retreat, "aisle retreat")
                if oblique:
                    aligned, contact = oblique_contact_prefix(
                        checker, initial, retreat[-1], tip_in_plan(proposal["precontact_tip"]),
                        rotation @ proposal["orientation"], tip_local, limits, entry, direction=direction,
                        travel=proposal["travel"] + .002, request=request, cap_geometry=(height, radius, side))
                    stage_samples["joint_connector"] = len(aligned)
                    tangent = retreat + aligned
                elif aisle_global_branch:
                    aligned = global_wrist_prefix(checker, initial, retreat[-1], tip_in_plan(proposal["precontact_tip"]),
                                                  rotation @ proposal["orientation"], tip_local, limits, entry)
                    stage_samples["joint_connector"] = len(aligned)
                    tangent = retreat + aligned
                else:
                    rotated = list(tip_pose_segment(checker, retreat[-1], tip_in_plan(proposal["retreat_tip"]),
                                                   rotation @ proposal["orientation"], tip_local, limits))
                    stage_samples["rotation"] = len(rotated)
                    check_stage_clear(checker, initial, rotated, "wrist rotation")
                    aligned = list(tip_pose_segment(checker, rotated[-1], tip_in_plan(proposal["precontact_tip"]),
                                                    rotation @ proposal["orientation"], tip_local, limits))
                    stage_samples["alignment"] = len(aligned)
                    check_stage_clear(checker, initial, aligned, "end stand-off connector")
                    tangent = retreat + rotated + aligned
            else:
                tangent = list(translated_prefix(checker, start, rotation @ proposal["tangent"], limits, .00012))
            prefix = [start, *tangent]
            if contact is None:
                contact = translated_prefix(checker, prefix[-1], (proposal["travel"] + .002) * direction,
                                            limits, .000075)
            prefix.extend(contact)
            entry["first_touches"] = first_touches(checker, poses, prefix, "r_gripper_finger_link", direction,
                                                    request, cap_geometry=(height, radius, side),
                                                    precontact_samples=len(tangent))
            entry["arm_samples"] = [q[checker.indices].tolist() for q in prefix]
            result["status"] = "dry_visual_end_touch_checked"
        except Rejected as exc:
            entry["reason"] = str(exc)
        finally:
            checker.start = start
            checker.place(initial, start)
            if progress:
                progress(result)
        if result["status"] == "dry_visual_end_touch_checked":
            break
    return result
