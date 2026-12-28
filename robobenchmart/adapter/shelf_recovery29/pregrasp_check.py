"""Validate a sensor-derived approach using the original torso-frame collision planner."""

from contextlib import redirect_stdout
import hashlib
import importlib.util
from io import StringIO

import numpy as np
from scipy.spatial.transform import Rotation

from dataset_station import as_array


PLANNER_SHA256 = "85956e4029c10a6169c545fa87ddaf33f0c6dff03692dcfe2e5be88f071f8a65"


def round_approaches(origin, axis, radius, height, measured, *, offsets=None, angles=None, jaw_sides=(1., -1.),
                     body_lean_deg=0., axial_end_margin_m=.035):
    if not .018 <= axial_end_margin_m <= .035:
        raise ValueError("grasp contact band is outside the reviewed axial margin")
    axis = np.asarray(axis, dtype=float)
    center = np.asarray(origin) + .5 * height * axis
    forward = np.array([0., 1., 0.])
    forward -= axis * (forward @ axis)
    if np.linalg.norm(forward) < .20:
        forward = np.array([0., 0., -1.])
        forward -= axis * (forward @ axis)
    forward /= np.linalg.norm(forward)
    along = (measured - center) @ axis
    # Follow the locally measured body, not the invisible neck or cap.
    for offset in ((-.065, -.095, -.035, 0., .035) if offsets is None else offsets):
        nearby = along[abs(along - offset) < .022]
        if abs(offset) + axial_end_margin_m >= .5 * height or len(nearby) < 12:
            continue
        if axial_end_margin_m < .035 and (np.count_nonzero((nearby >= offset + .002) & (nearby <= offset + .012)) < 4
                                         or np.count_nonzero((nearby <= offset - .002) & (nearby >= offset - .012)) < 4):
            continue
        grasp = center + offset * axis
        for angle in ((-24., -36., -48., 0., 24., 48., -67.) if angles is None else angles):
            f = Rotation.from_rotvec(np.deg2rad(angle) * axis).apply(forward)
            lean = np.deg2rad(body_lean_deg)
            f = np.cos(lean) * f + np.sin(lean) * axis
            if f[1] < .18 and f[2] > -.38:
                continue
            for side in jaw_sides:
                c = side * np.cross(axis, f)
                c /= np.linalg.norm(c)
                matrix = np.column_stack((f, c, np.cross(f, c)))
                setback = max(.115, 2 * radius + .040)
                insert = grasp - .76 * radius * f
                p = insert - setback * f
                yield dict(stage="pregrasp", xyz=p.tolist(), basis=matrix.tolist(),
                           grasp_xyz=insert.tolist(), offset_m=offset, angle_deg=angle, jaw_side=side,
                           setback_m=setback, body_lean_deg=body_lean_deg)


def load_planner(env, frozen_file):
    import mplib

    if hashlib.sha256(frozen_file.read_bytes()).hexdigest() != PLANNER_SHA256:
        raise ValueError("unexpected frozen torso-frame planning source")
    spec = importlib.util.spec_from_file_location("archived_frame_consistent_planner", frozen_file)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    mplib.set_global_seed(113)
    planner=source.FrameConsistentPlanner(env, debug=False, vis=False, print_env_info=False,
                                          verbose=False, joint_vel_limits=.9, joint_acc_limits=2.5)
    import os
    if os.environ.get("CONTACT_SECTIONS")=="1":
        from profile_collision import check_planner
        count=check_planner(env.unwrapped,planner.planner.planning_world)
        print("CHECKED_STOCK_SHAPES",count,flush=True)
    return planner


def insertion_points(waypoint, stride=.009):
    start = np.asarray(waypoint["xyz"], dtype=float)
    via = list(waypoint.get("via_xyz", ()))
    nodes = np.asarray([start, *via, waypoint["grasp_xyz"]], dtype=float)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or not np.isfinite(nodes).all():
        raise ValueError("invalid Cartesian insertion samples")
    for segment, (a, z) in enumerate(zip(nodes[:-1], nodes[1:]), 1):
        n = max(1, int(np.ceil(np.linalg.norm(z - a) / stride)))
        for i in range(1, n + 1):
            yield segment, a + (z - a) * (i / n)


def screen_endpoint(b, planner, frame, basis, waypoint, seed, mask):
    import mplib

    pp = planner.planner
    p = frame[:3, :3] @ np.asarray(waypoint["grasp_xyz"], dtype=float) + frame[:3, 3]
    goal = planner._transform_pose_for_planning(b.agent.build_grasp_pose(basis[:, 0], basis[:, 1], p))
    messages = StringIO()
    with redirect_stdout(messages):
        status, _ = pp.IK(mplib.Pose(p=goal.p, q=goal.q), seed.copy(), mask, n_init_qpos=16,
                          return_closest=True, verbose=True)
    pairs = sorted({line for line in messages.getvalue().splitlines() if line.startswith("Collision between")})
    return str(status), pairs


def validate(env, frame, waypoints, frozen_file, admit_carry=None, *, admit_joint_route=None,
             dry_run_start_q=None, record_attempt=None):
    import mplib

    b = env.unwrapped
    planner = load_planner(env, frozen_file)
    pp = planner.planner
    world = pp.planning_world
    full = as_array(b.agent.robot.get_qpos()).reshape(-1)[4:].astype(float)
    if dry_run_start_q is not None:
        if admit_joint_route is None:
            raise ValueError("virtual starting jaw requires full route verification")
        reference = np.asarray(dry_run_start_q, dtype=float)
        if reference.shape != full.shape:
            raise ValueError("virtual starting jaw shape does not match the chain")
        full = reference.copy()
        pp.robot.set_qpos(full, True)
    indices = pp.move_group_joint_indices
    if len(indices) != 7 or max(indices) >= len(full):
        raise ValueError("the archived planning chain is not the expected seven-axis arm")
    start = full[indices]
    world.set_qpos_all(start)
    if world.check_collision():
        return dict(status="rejected", detail="pregrasp starts with collision")
    mask = np.ones(len(full), dtype=bool)
    mask[indices] = False
    attempts = []
    best_approach = None

    def reject(row):
        attempts.append(row)
        if record_attempt is not None:
            record_attempt(dict(status="rejected", **row))

    for waypoint in waypoints:
        if waypoint["stage"] != "pregrasp":
            raise ValueError("expected a sensor-derived pregrasp waypoint")
        world.set_qpos_all(start)
        if record_attempt is not None:
            record_attempt(dict(status="checking", waypoint=waypoint))
        m = frame[:3, :3] @ np.asarray(waypoint["basis"], dtype=float)
        p = frame[:3, :3] @ np.asarray(waypoint["xyz"], dtype=float) + frame[:3, 3]
        goal = b.agent.build_grasp_pose(m[:, 0], m[:, 1], p)
        local = planner._transform_pose_for_planning(goal)
        status, solution = pp.IK(mplib.Pose(p=local.p, q=local.q), full.copy(), mask, n_init_qpos=24,
                                 return_closest=True)
        if status == "Success":
            if waypoint.get("via_xyz"):
                end_status, pairs = screen_endpoint(b, planner, frame, m, waypoint, solution, mask)
                if end_status != "Success":
                    reject(dict(waypoint=waypoint, reason="terminal grasp IK screen failed",
                                terminal_screen=dict(status=end_status, collisions=pairs)))
                    continue
            result = pp.plan_qpos([solution], full.copy(), time_step=b.control_timestep,
                                  planning_time=1.5, rrt_range=.06, simplify=True)
            if result["status"] == "Success":
                checked = validate_path(b, planner, full, indices, start, result, goal)
                if checked["status"] == "pregrasp_validated_without_execution":
                    q1 = np.asarray(checked.pop("final_q"))
                    if "grasp_xyz" in waypoint:
                        result = insertion(b, planner, frame, m, waypoint, q1, indices, mask)
                        if result["status"] == "insertion_validated_without_execution":
                            carry = None
                            if admit_carry is not None or admit_joint_route is not None:
                                carry = (admit_joint_route(checked, result, waypoint) if admit_joint_route is not None
                                         else admit_carry(result["terminal_q"]))
                                if carry["status"] != "extraction_path_validated":
                                    reject(dict(waypoint=waypoint, reason="grasp has no predicted safe exit",
                                                predicted_extraction=carry))
                                    continue
                            return dict(checked, chosen=waypoint, insertion=result,
                                        predicted_extraction=carry, previous_rejections=attempts)
                    else:
                        result = dict(status="rejected", detail="no catalog insertion candidate")
                    if best_approach is None:
                        best_approach = dict(checked, chosen=waypoint, insertion=result)
                    reject(dict(waypoint=waypoint, reason=result["detail"], insertion=result))
                    continue
                status = checked["detail"]
            else:
                status = result["status"]
        reject(dict(waypoint=waypoint, reason=str(status)))
    if best_approach is not None and admit_carry is None and admit_joint_route is None:
        return dict(best_approach, previous_rejections=attempts)
    detail = ("no jointly admitted insertion and payload exit" if admit_carry is not None or admit_joint_route is not None
              else "no swept collision-free pregrasp")
    return dict(status="rejected", detail=detail, attempts=attempts)


def validate_path(b, planner, full, indices, start, result, goal):
    pp = planner.planner
    world = pp.planning_world
    path = np.asarray(result["position"], dtype=float)
    if path.ndim != 2 or path.shape[1] != 7 or not 1 <= len(path) <= 360 or not np.isfinite(path).all():
        return dict(status="rejected", detail="invalid or unbounded IK path")
    dt = float(b.control_timestep)
    steps = np.vstack((start, start, path, path[-1]))
    speed = float(np.max(np.abs(np.diff(steps, axis=0))) / dt)
    accel = float(np.max(np.abs(np.diff(steps, n=2, axis=0))) / dt ** 2)
    if speed > .9001 or accel > 2.501:
        try:
            path = stretch(path, start, dt, budget=360)
        except ValueError:
            return dict(status="rejected", detail="path exceeds original dynamic limits within tick budget",
                        max_velocity_rad_s=speed, max_accel_rad_s2=accel)
        steps = np.vstack((start, start, path, path[-1]))
        speed = float(np.max(np.abs(np.diff(steps, axis=0))) / dt)
        accel = float(np.max(np.abs(np.diff(steps, n=2, axis=0))) / dt ** 2)
    previous = np.vstack((start, path[:-1]))
    for q in np.stack(((previous + path) * .5, path), axis=1).reshape(-1, 7):
        world.set_qpos_all(q)
        if world.check_collision():
            return dict(status="rejected", detail="pregrasp swept path is in collision")
    final = full.copy()
    final[indices] = path[-1]
    pp.pinocchio_model.compute_forward_kinematics(final)
    actual_goal = planner.world_from_plan * pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
    endpoint_error = float(np.linalg.norm(actual_goal.p - goal.p))
    if endpoint_error > .012:
        return dict(status="rejected", detail="pregrasp FK endpoint drift", endpoint_error_m=endpoint_error)
    return dict(status="pregrasp_validated_without_execution", arm_steps=len(path), endpoint_error_m=endpoint_error,
                max_velocity_rad_s=speed, max_accel_rad_s2=accel, swept_collision_samples=2 * len(path),
                arm_path=path.tolist(), final_q=final.tolist())


def stretch(path, start, dt, budget):
    """Stretch only the clock of the joint polyline; preserve the endpoints."""
    nodes = np.vstack((start, path))
    clock = np.arange(len(nodes), dtype=float)
    for n in range(len(path), budget + 1):
        t = np.linspace(0., len(path), n + 1)[1:]
        candidate = np.stack([np.interp(t, clock, column) for column in nodes.T], axis=1)
        speed = np.diff(np.vstack((start, candidate)), axis=0) / dt
        acc = np.diff(np.vstack((np.zeros((1, 7)), speed, np.zeros((1, 7)))), axis=0) / dt
        if np.abs(speed).max() <= .9 and np.abs(acc).max() <= 2.5:
            return candidate
    raise ValueError("retiming exceeded the original acceleration or tick limit")


def insertion(b, planner, frame, world_basis, waypoint, start, indices, mask):
    import mplib

    pp = planner.planner
    world = pp.planning_world
    cartesian = list(insertion_points(waypoint))
    n = len(cartesian)
    current = start.copy()
    samples = []
    for i, (segment, point) in enumerate(cartesian, 1):
        goal = b.agent.build_grasp_pose(world_basis[:, 0], world_basis[:, 1],
                                        frame[:3, :3] @ point + frame[:3, 3])
        local = planner._transform_pose_for_planning(goal)
        world.set_qpos_all(current[indices])
        diagnostics = StringIO()
        with redirect_stdout(diagnostics):
            status, q = pp.IK(mplib.Pose(p=local.p, q=local.q), current.copy(), mask,
                              n_init_qpos=8, return_closest=True, verbose=True)
        if status != "Success" or np.abs(q[indices] - current[indices]).max() > .24:
            collisions = sorted({line for line in diagnostics.getvalue().splitlines()
                                 if line.startswith("Collision between")})
            return dict(status="rejected", detail="no connected IK for insertion", reached_cartesian=i-1,
                        total_cartesian=n, failed_segment=segment, native_status=str(status),
                        rejected_ik_collisions=collisions)
        next_q = np.asarray(q, dtype=float)
        pp.pinocchio_model.compute_forward_kinematics(next_q)
        actual = planner.world_from_plan * pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
        if np.linalg.norm(actual.p - goal.p) > .008:
            return dict(status="rejected", detail="insertion left straight line tolerance", reached_cartesian=i-1)
        samples.append(next_q[indices])
        current = next_q
    try:
        path = stretch(np.asarray(samples), start[indices], float(b.control_timestep), budget=240)
    except ValueError as error:
        return dict(status="rejected", detail=str(error))
    previous = np.vstack((start[indices], path[:-1]))
    for q in np.stack(((previous + path) * .5, path), axis=1).reshape(-1, 7):
        world.set_qpos_all(q)
        if world.check_collision():
            return dict(status="rejected", detail="insertion swept path is in collision")
    return dict(status="insertion_validated_without_execution", arm_steps=len(path), arm_path=path.tolist(),
                terminal_q=current.tolist(),
                total_cartesian=n, swept_collision_samples=2 * len(path))
