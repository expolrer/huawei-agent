"""Acquire additional robot-head views without changing the grasp or station."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from dataset_station import as_array, capture
from full_shelf_recovery_probe import matrix
from post_close import checked_head_scan
from recovery import Rejected


HEAD_GOALS = ((-.27, .22), (.27, .22))
HEAD_CANDIDATE_GOALS = ((-.38, .10), (-.38, .27), (-.27, .22), (-.12, .12),
                        (.05, .26), (.18, .06), (.38, .10), (.38, .27))


def observed_package_hypotheses(package):
    poses = [np.asarray(package, dtype=float).copy()]
    for sign in product((-1., 1.), repeat=3):
        variant = poses[0].copy()
        variant[:3, 3] += np.array(sign) * [.001, .0006, .0006]
        poses.append(variant)
    return poses


def rank_head_goal(report):
    usable = []
    for view in report["views"].values():
        trials = view.get("pose_separation", [])
        if (view.get("visible_pixels", 0) >= 12 and view.get("visible_span_m", 0.) >= .024
                and len(trials) == 3 and all(p["common_pixels"] >= 12 for p in trials)):
            usable.append((min(p["absolute_p90_m"] for p in trials), view["visible_pixels"]))
    return max(usable) if usable else None


def informative_head_goals(checker, package, asset, palette, closed_jaws, *, lateral_height_contrasts=False):
    from grasp_visibility import GraspVisibility
    from radial_pose import axes

    visibility = GraspVisibility(checker, asset)
    visibility.verify_calibration()
    q = checker.start.copy()
    q[checker.jaws] = closed_jaws
    names = [joint.name for joint in checker.b.agent.robot.get_active_joints()][4:]
    indices = [names.index(name) for name in ("head_pan_joint", "head_tilt_joint")]
    frame = checker.scene.plan_from_slot
    height = visibility.height
    center = package[:3, 3] + .5 * height * package[:3, 2]
    a, _ = axes(package[:3, 2])
    rotation = Rotation.from_rotvec(np.deg2rad(.35) * a).as_matrix()
    body_contrasts = []
    if lateral_height_contrasts:
        for delta in ([0., -.0006, 0.], [0., 0., -.0006], [0., -.0006, -.0006]):
            difference = np.eye(4)
            difference[:3, 3] = delta
            body_contrasts.append(frame @ difference @ np.linalg.inv(frame))
    else:
        # Observation-only alternatives from the preceding accepted-pixel audit.
        for x in (-.0002, 0., .0002):
            difference = np.eye(4)
            difference[:3, :3] = rotation
            difference[:3, 3] = center - rotation @ center + [x, -.00035, .00035]
            body_contrasts.append(frame @ difference @ np.linalg.inv(frame))
    forecasts = []
    ranked = []
    for goal in HEAD_CANDIDATE_GOALS:
        forecast = visibility.score(q, package, head_offsets=np.asarray(goal) - q[indices],
                                    palette=palette, contrasts=tuple(body_contrasts), head_only=True)
        rank = rank_head_goal(forecast)
        forecasts.append(dict(goal_rad=list(goal), details=forecast, ranking=rank))
        if rank is not None:
            ranked.append((rank, goal))
    selected = []
    for _, goal in sorted(ranked, reverse=True):
        if all(abs(goal[0] - previous[0]) >= .22 for previous in selected):
            selected.append(goal)
        if len(selected) == 2:
            break
    return selected, forecasts


def sample_head_views(guard, frame, planner, package, arm, grip, out, stage, evidence, *, goals=HEAD_GOALS,
                      after_motion=False, truth_log=None, offset_log=None, attached=True, on_capture=None):
    hold = guard.hold
    poses = observed_package_hypotheses(package)
    evidence.update(status="head_acquisition_started", commands=0, accepted=[], routes=[], motion_authorized=False)
    initial = matrix(guard.target)
    base_arm = hold.joints_now()[4:11]
    ids = [hold.joints[name][0] for name in ("head_pan_joint", "head_tilt_joint")]
    head_now = lambda: as_array(hold.robot.get_qpos())[0, ids]
    original_head = head_now().copy()
    if stage == "held" and not guard.held():
        raise Rejected("head-only acquisition requires confirmed bilateral grasp")

    def step(head):
        evidence["commands"] += 1
        guard.step(arm, grip, head=head)
        arm_drift = float(np.max(abs(hold.joints_now()[4:11] - base_arm)))
        actual = matrix(guard.target)
        shift = float(np.linalg.norm(actual[:3, 3] - initial[:3, 3]))
        turn = float(Rotation.from_matrix(actual[:3, :3] @ initial[:3, :3].T).magnitude())
        evidence["peak_target_shift_m"] = max(evidence.get("peak_target_shift_m", 0.), shift)
        evidence["peak_target_turn_deg"] = max(evidence.get("peak_target_turn_deg", 0.), float(np.rad2deg(turn)))
        evidence["peak_arm_drift_rad"] = max(evidence.get("peak_arm_drift_rad", 0.), arm_drift)
        if arm_drift > .004 or shift > .0005 or turn > np.deg2rad(1.):
            raise Rejected("head-only motion changed the arm or target beyond its observation window")
        if stage == "held":
            forces = guard.finger_readback()
            if not guard.held() or any(not row["passes_grasp_check"] or row["force_n"] > 1.2
                                      for row in forces.values()):
                raise Rejected("head-only motion did not preserve verified finger contact")

    for index, (pan, tilt) in enumerate(goals, 1):
        record = checked_head_scan(hold.env, guard.target, frame, planner, poses, tilt, pan, attached=attached)
        evidence["routes"].append(record)
        if record["status"] != "head_scan_path_verified":
            continue
        path = np.asarray(record.pop("head_path"))
        for command in np.vstack((path[1:], np.repeat(path[-1:], 16, axis=0))):
            step(command)
        error = float(np.max(abs(head_now() - path[-1])))
        label = f"{stage}_after_motion" if after_motion else stage
        name = f"recipe_head_{label}_{index}.npz"
        capture(hold.env.get_obs(), out / name, include_right_head=True)
        if on_capture is not None:
            on_capture(name)
        if truth_log is not None:
            truth_log[name] = np.linalg.solve(frame, matrix(guard.target)).tolist()
        if offset_log is not None:
            from held_truth_calibration import capture_offset_views
            offset_log[name] = capture_offset_views(hold.env, out, name, frame)
        for command in np.vstack((path[-2::-1], np.repeat(path[:1], 16, axis=0))):
            step(command)
        returned = float(np.max(abs(head_now() - original_head)))
        record.update(file=name, observed_goal_error_rad=error, observed_return_error_rad=returned)
        if returned > .005:
            raise Rejected("head did not return to its verified observation start")
        if error <= .005:
            evidence["accepted"].append(dict(view=index, file=name))
    evidence["status"] = "head_acquisition_complete" if evidence["accepted"] else "head_acquisition_unavailable"
