"""Screen an independent approach corridor against recorded adverse states."""

import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import smooth_carry_timing
from full_shelf_recipe_close96 import avoid_observed_elbow_state, fit_local_bypass_pose, slow_interpolation, verify_open_replay
from recovery import Rejected
from shelf_arm_frames import require_arm_frames


def checked_witness(path, sha, station_sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise Rejected("recorded stop digest does not match")
    doc = json.loads(raw)
    if doc.get("aligned_stations_sha256") != station_sha:
        raise Rejected("recorded arm neighborhood must use the current host station")
    trial, = doc["trials"]
    if trial["case"] != "cola" or trial["impulse"] != "cola_outer_edge" or trial["slot"] != [2, 1, 1]:
        raise Rejected("recorded stop is not the same cola disturbance and station")
    physical = trial["active_view"]["physical"]
    if physical["closure_commands"] != 0 or physical["reason"] != "neighbor displacement above 1.5 mm":
        raise Rejected("requires a verified neighbor stop during open approach")
    trace = physical["neighbor_substep_audit"]["samples"]
    onset = next((i for i, row in enumerate(trace)
                  if np.linalg.norm(row["neighbor_displacement_world_m"]) > .0001), None)
    if onset is None:
        raise Rejected("recorded stop does not contain the first displacement neighborhood")
    arm = np.asarray([row["measured_arm_rad"] for row in trace[max(0, onset-12):onset+13]], dtype=float)
    if arm.ndim != 2 or arm.shape[1] != 7 or len(arm) < 8 or not np.isfinite(arm).all():
        raise Rejected("recorded stop has no usable arm neighborhood")
    return arm, dict(sha256=sha, original_stop_command=physical["approach_commands"],
                     observed_onset_command=trace[onset]["command"], witness_samples=len(arm))


def route_separation(tip, start, route, witness):
    path = np.vstack((start, route))
    intervals = np.stack(((path[:-1] + path[1:]) / 2., path[1:]), axis=1).reshape(-1, 7)
    pts = np.array([tip(q)[:3, 3] for q in intervals])
    old_pts = np.array([tip(q)[:3, 3] for q in witness])
    tcp_distance = np.linalg.norm(pts[:, None] - old_pts, axis=2)
    joint_distance = np.linalg.norm(intervals[:, None] - witness, axis=2)
    return dict(minimum_tcp_distance_m=float(tcp_distance.min()), minimum_joint_distance_rad=float(joint_distance.min()),
                tcp_closest_sample=int(np.unravel_index(tcp_distance.argmin(), tcp_distance.shape)[0]),
                nearest_joint_witness=int(np.unravel_index(joint_distance.argmin(), joint_distance.shape)[1]),
                samples=len(pts), admitted=bool(tcp_distance.min() >= .015 and joint_distance.min() >= .055))


def reverse_cartesian_samples(pose, shelf_axes, lift_sign, lower_guard_pitch=None, *, style="ordinary"):
    previous_point = np.zeros(3)
    previous_angle = 0.
    # Coordinates are shelf lateral, depth, and height, measured from the final grasp.
    pitch = -lift_sign if lower_guard_pitch is None else lower_guard_pitch
    if style == "optical_tail":
        retreat_axis = -shelf_axes.T @ pose[:3, 2]
        dock = .035 * retreat_axis
        waypoints = ((dock, 0.), (dock + [.018, -.038, .002], 0.), (dock + [.032, -.112, .006], 0.))
    elif style == "dogleg":
        waypoints = (([0., -.030, 0.], 0.), ([.020, -.075, -.028], 0.), ([.035, -.136, -.044], 0.))
    else:
        waypoints = (([0., -.018, lift_sign * .022], 0.), ([0., -.052, lift_sign * .048], pitch * 14.),
                     ([.018, -.120, lift_sign * .048], pitch * 18.))
    for end, angle in waypoints:
        point = np.asarray(end, dtype=float)
        steps = max(2, int(np.ceil(np.linalg.norm(point - previous_point) / .006)))
        for u in np.linspace(0., 1., steps + 1)[1:]:
            current = pose.copy()
            current[:3, 3] += shelf_axes @ ((1. - u) * previous_point + u * point)
            angle_rad = np.deg2rad((1. - u) * previous_angle + u * angle)
            current[:3, :3] = Rotation.from_rotvec(shelf_axes[:, 0] * angle_rad).as_matrix() @ pose[:3, :3]
            yield current
        previous_point, previous_angle = point, angle


DISTINCT_MAX_SAMPLES = 360
DISTINCT_SLOWDOWN = 3


def measured_command_pace(start, path, dt):
    commands = slow_interpolation(start, path, DISTINCT_SLOWDOWN)
    padded = np.vstack((start, start, commands, commands[-1]))
    speed = float(np.max(np.abs(np.diff(padded, axis=0))) / dt)
    acceleration = float(np.max(np.abs(np.diff(padded, n=2, axis=0))) / dt**2)
    return dict(command_count=len(commands), peak_speed_rad_s=speed,
                peak_acceleration_rad_s2=acceleration, admitted=speed <= .9 and acceleration <= 2.5)


def arm_redundancy_paths(check, tip, start, path, witness, separation, dt, record):
    closest = witness[separation["nearest_joint_witness"]]
    center = int(np.argmin(np.linalg.norm(path - closest, axis=1)))
    width = min(22, center, len(path) - center - 1)
    if width < 12:
        raise Rejected("the elbow correction has insufficient room before the final grasp")
    for variant, info in avoid_observed_elbow_state(check, path, closest, half_window=width,
                                                   amplitudes=(.045, -.045, .085, -.085), planned_center=center):
        row = dict(info)
        record.append(row)
        try:
            timed = variant
            row["execution_pace"] = measured_command_pace(start, timed, dt)
            if not row["execution_pace"]["admitted"]:
                shifted = np.vstack((variant[::2], variant[-1]))
                timed = smooth_carry_timing(shifted, start, dt, DISTINCT_MAX_SAMPLES)
                row["retimed_execution_pace"] = measured_command_pace(start, timed, dt)
                if not row["retimed_execution_pace"]["admitted"]:
                    raise Rejected("retimed elbow correction exceeds the original command pace")
            row["route_separation"] = route_separation(tip, start, timed, witness)
            if not row["route_separation"]["admitted"]:
                raise Rejected("elbow correction still approaches the recorded arm neighborhood")
            yield timed, row
        except Rejected as exc:
            row["reason"] = str(exc)


def plan_distinct(check, tip, family, q, witness, dt, *, lower_guard_pitch=None, style="ordinary",
                  separated_staging=False, elbow_clearance=False):
    seed = check.start.copy()
    ids = check.indices
    origin = q[ids].copy()
    end_pose = tip(origin)
    limits = np.asarray(check.pp.joint_limits)[ids]
    result = dict(status="no_distinct_approach_admitted", variants=[])
    for sign in ((-1.,) if lower_guard_pitch is not None or style != "ordinary" else (1., -1.)):
        row = dict(corridor="above" if sign > 0 else "below", lower_guard_pitch=lower_guard_pitch,
                   style=style, separated_staging=separated_staging)
        result["variants"].append(row)
        reverse = [origin]
        try:
            for i, goal in enumerate(reverse_cartesian_samples(end_pose, check.scene.plan_from_slot[:3, :3], sign,
                                                                lower_guard_pitch, style=style)):
                current = reverse[-1]
                low = np.maximum(current - .14, limits[:, 0] + 1e-7)
                high = np.minimum(current + .14, limits[:, 1] - 1e-7)
                arm, linear, angular = fit_local_bypass_pose(tip, goal, np.clip(current, low, high), low, high)
                if linear > .00025 or angular > .10:
                    row.update(ik_stop_sample=i, ik_error_m=linear, ik_error_deg=angular)
                    raise Rejected("continuous Cartesian connector has no local inverse solution")
                reverse.append(arm)
            check.place(family[0], seed)
            staging = seed.copy()
            staging[ids] = reverse[-1]
            connector = check.pp.plan_qpos([staging], seed.copy(), time_step=dt, planning_time=1.2,
                                           rrt_range=.06, simplify=True)
            if connector["status"] != "Success":
                raise Rejected(f"connector planner: {connector['status']}")
            via = np.asarray(connector["position"], dtype=float)
            if via.ndim != 2 or via.shape[1] != 7 or not len(via) or not np.isfinite(via).all():
                raise Rejected("connector did not produce finite seven-axis positions")
            if np.max(abs(via[-1] - reverse[-1])) > .002:
                raise Rejected("connector did not reach the exact new staging point")
            thin = via[::max(1, len(via)//36)]
            insert = np.asarray(reverse[-2::-1])
            bridge = np.vstack((thin, reverse[-1]))
            if separated_staging:
                after = smooth_carry_timing(insert, reverse[-1], dt, DISTINCT_MAX_SAMPLES - 20)
                before = smooth_carry_timing(bridge, seed[ids], dt, DISTINCT_MAX_SAMPLES - len(after) - 1)
                path = np.vstack((before, before[-1:], after))
                row["staging_sample"] = len(before)
            else:
                path = smooth_carry_timing(np.vstack((bridge, insert)), seed[ids], dt, DISTINCT_MAX_SAMPLES)
            row["route_separation"] = route_separation(tip, seed[ids], path, witness)
            separation = row["route_separation"]
            if separation["admitted"]:
                paths = ((path, row),)
            elif elbow_clearance and separation["minimum_tcp_distance_m"] >= .015:
                row["elbow_variants"] = []
                paths = arm_redundancy_paths(check, tip, seed[ids], path, witness, separation, dt, row["elbow_variants"])
            else:
                raise Rejected("approach still enters the measured adverse arm neighborhood")
            for actual_path, variant_row in paths:
                try:
                    pace = measured_command_pace(seed[ids], actual_path, dt)
                    if not pace["admitted"]:
                        variant_row["final_execution_pace"] = pace
                        raise Rejected("approach exceeds the original command pace")
                    require_arm_frames(check, seed[ids], actual_path, variant_row)
                    variant_row["collision_diagnostics"] = []
                    variant_row["hypotheses"] = verify_open_replay(check, family[0], actual_path,
                                                                     diagnostics=variant_row["collision_diagnostics"])
                except Rejected as exc:
                    variant_row["reason"] = str(exc)
                    continue
                return dict(result, status="open_approach_checked", arm_path_rad=actual_path.tolist())
        except Rejected as exc:
            row["reason"] = str(exc)
            continue
        row.setdefault("reason", "no correction admits the complete approach")
    return result
