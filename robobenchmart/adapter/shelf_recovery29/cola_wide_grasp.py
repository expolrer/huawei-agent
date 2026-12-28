"""Check whether a bottle's load-bearing wide contact pair is reachable from the dataset station."""

from itertools import product

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from cherry_visual_retarget29 import connected_wrist_branch, wrist_ik_goals
from recovery import Rejected
from screen_supported_roll_arm96 import common_closed_jaws
from shelf_arm_frames import require_arm_frames


def trying_poses(contacts, yaw_band):
    p = np.asarray(contacts, dtype=float)
    if p.shape != (2, 3) or not np.isfinite(p).all():
        raise ValueError("wide grasp requires two finite shelf-frame contacts")
    jaw = p[1] - p[0]
    if not .039 <= np.linalg.norm(jaw) <= .088:
        raise ValueError("wide grasp candidate lies outside the reviewed aperture")
    jaw /= np.linalg.norm(jaw)
    front = np.array([0., 1., 0.]) - jaw * jaw[1]
    if np.linalg.norm(front) < .12:
        front = np.array([0., 0., -1.]) + jaw * jaw[2]
    front /= np.linalg.norm(front)
    for sign, pitch in product((1., -1.), yaw_band):
        axis = sign * jaw
        forward = Rotation.from_rotvec(np.deg2rad(pitch) * jaw).apply(front)
        if forward[1] < -.10:
            continue
        yield sign, pitch, p.mean(axis=0), np.column_stack((np.cross(axis, forward), axis, forward))


def paired_witness_error(contacts, observed):
    goal, got = np.asarray(contacts), np.asarray(observed)
    if goal.shape != (2, 3) or got.shape != (2, 3):
        raise ValueError("paired witnesses must both contain two positions")
    return float(min(np.linalg.norm(goal - order, axis=1).max() for order in (got, got[::-1])))


def plan_preshape(target_aperture, gap_min, gap_mid, opened):
    slope = (gap_mid - gap_min) / .020
    if not (1.9 <= slope <= 2.1 and .025 <= gap_min <= .055 and .039 <= target_aperture <= .088):
        raise Rejected("cannot confirm the coupled jaw geometry for the aisle preshape")
    return min(opened, max(.021, .020 + (target_aperture + .010 - gap_min) / slope))


def screen_free_wrist_reach(checker, pose, candidate_rows, measured_arm):
    """Separate arm reach from the closing-axis constraint; no free-wrist pose is a grasp proof."""
    from cola_contact_torque import minimum_gripper_gap

    start = checker.start.copy()
    idx, jaws = checker.indices, checker.jaws
    lo, hi = np.asarray(checker.pp.joint_limits)[idx].T
    plan = checker.scene.plan_from_slot
    fk = checker.pp.pinocchio_model
    config = dict(status="wide_grasp_free_wrist_diagnosed", arm_commands=0, trials=[])
    gap0, gap1 = (minimum_gripper_gap(checker, jaw_m=m) for m in (.020, .040))
    for i, source in enumerate(candidate_rows):
        points = np.asarray(source["contact_shelf_m"], dtype=float)
        mid = plan[:3, :3] @ points.mean(axis=0) + plan[:3, 3]
        template = start.copy()
        template[jaws] = plan_preshape(float(np.linalg.norm(points[0] - points[1])), gap0, gap1,
                                       float(min(start[jaws])))

        def pose_at(arm):
            q = template.copy()
            q[idx] = arm
            fk.compute_forward_kinematics(q)
            return q, fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

        for j, (elbow, wrist) in enumerate(((0., 0.), (.24, .40), (-.24, -.40), (.36, -.60), (-.36, .60))):
            seed = np.clip(measured_arm + [0., 0., 0., elbow, 0., 0., wrist], lo, hi)
            for z in (0., .012):
                def residual(arm):
                    _, p = pose_at(arm)
                    return np.r_[p[:3, 3] + p[:3, 2] * z - mid, .001 * (arm - seed)]

                fit = least_squares(residual, seed, bounds=(lo, hi), max_nfev=65)
                q, palm = pose_at(fit.x)
                error = float(np.linalg.norm(palm[:3, 3] + palm[:3, 2] * z - mid))
                row = dict(candidate=i, seed=j, pad_z_m=z, translation_error_m=error, position_reached=error <= .00065)
                config["trials"].append(row)
                if not row["position_reached"]:
                    continue
                checker.place(pose, q)
                hits = checker.world.check_collision()
                row["collision_pairs"] = sorted({tuple(sorted((c.link_name1, c.link_name2))) for c in hits})
                row["clear_at_unconstrained_wrist"] = not hits
                closing = plan[:3, :3] @ (points[1] - points[0])
                row["closing_axis_mismatch_deg"] = float(np.rad2deg(np.arccos(np.clip(
                    abs(palm[:3, 1] @ closing) / np.linalg.norm(closing), 0., 1.))))
        checker.place(pose, start)
    return config


def preview_aisle_reposition(checker, pose, model, candidate_rows):
    from cola_supported_pivot import check_payload_path

    cell = checker.shelf_arm_frames.cell
    limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    geometry = dict(status="aisle_reposition_no_verified_grasp", arm_commands=0, branches=[])
    surface = model.support_points(144)
    for meters in (.005, .010, .015):
        row = dict(shift_m=meters, path_gate={})
        geometry["branches"].append(row)
        path = np.repeat(pose[None], 1 + int(round(meters / .0005)), axis=0)
        path[:, 1, 3] -= np.linspace(0., meters, len(path))
        if not check_payload_path(checker, pose, path, surface, limits, row["path_gate"], deck_faces_only=True):
            row["status"] = "payload_path_rejected"
            continue
        moved = [dict(r, contact_shelf_m=(np.asarray(r["contact_shelf_m"]) + [0., -meters, 0.]).tolist())
                 for r in candidate_rows[:1]]
        check = check_wide_grasp(checker, path[-1], moved, mode="preshape-front")
        row.update(status=check["status"], checked_grasp=check)
        if check["status"] == "wide_grasp_geometry_checked":
            geometry["status"] = "aisle_reposition_makes_grasp_geometrically_reachable"
            break
    return geometry


def preview_shoulder_rise(checker, pose, model, candidate_rows):
    from cola_contact_torque import supported_response
    from cola_supported_pivot import check_payload_path

    cell = checker.shelf_arm_frames.cell
    limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    surface = model.support_points(144)
    report = dict(status="shoulder_rise_no_verified_grasp", arm_commands=0, branches=[])
    base = np.asarray(candidate_rows[0]["contact_shelf_m"])
    for degrees in (2., 4., 6., 8., 12., 18.):
        row = dict(degrees=degrees, path_gate={})
        report["branches"].append(row)
        path = np.asarray([supported_response(pose, surface, np.deg2rad(theta))
                           for theta in np.linspace(0., degrees, 1 + int(np.ceil(degrees / .5)))])
        transform = path[-1] @ np.linalg.inv(pose)
        contacts = base @ transform[:3, :3].T + transform[:3, 3]
        row["neck_rise_m"] = float(np.mean(contacts[:, 2] - base[:, 2]))
        if not check_payload_path(checker, pose, path, surface, limits, row["path_gate"], deck_faces_only=True):
            row["status"] = "payload_path_rejected"
            break
        candidate = [dict(candidate_rows[0], contact_shelf_m=contacts.tolist())]
        check = check_wide_grasp(checker, path[-1], candidate, mode="preshape-front")
        row.update(status=check["status"], checked_grasp=check)
        if check["status"] == "wide_grasp_geometry_checked":
            report["status"] = "shoulder_rise_makes_grasp_geometrically_reachable"
            break
    return report


def check_wide_grasp(checker, pose, candidate_rows, *, mode):
    start = checker.start.copy()
    indices = checker.indices
    limits = np.asarray(checker.pp.joint_limits)[indices]
    plan = checker.scene.plan_from_slot
    shelf_from_plan = np.linalg.inv(plan)
    result = dict(status="wide_grasp_geometry_not_admitted", mode=mode, arm_commands=0, candidates=[])
    yaw = (-25., 0., 25.) if mode in ("wide-front", "preshape-front") else (-60., -40., 40., 60.)
    model = checker.pp.pinocchio_model
    family = np.repeat(pose[None], 3, axis=0)
    family[:, 0, 3] += [0., -.001, .001]
    preshape = mode in ("preshape-front", "preshape-oblique")
    if preshape:
        from cola_contact_torque import minimum_gripper_gap

        gap0, gap1 = (minimum_gripper_gap(checker, jaw_m=m) for m in (.020, .040))
        result["preshape_calibration_m"] = [gap0, gap1]
    for number, candidate in enumerate(candidate_rows):
        contacts = candidate["contact_shelf_m"]
        preset = start.copy()
        if preshape:
            aperture = float(np.linalg.norm(np.subtract(*contacts)))
            qjaw = plan_preshape(aperture, gap0, gap1, float(min(start[checker.jaws])))
            preset[checker.jaws] = qjaw
            for variant in family:
                checker.place(variant, start)
                for state in np.linspace(start, preset, 17):
                    checker.place(variant, state)
                    if checker.world.check_collision():
                        raise Rejected("preshaping the jaws at the exact dataset station is not collision free")
        for sign, pitch, middle, basis in trying_poses(contacts, yaw):
            for tip_z in (0., .012):
                row = dict(candidate=number, jaw_orientation=sign, wrist_pitch_deg=pitch, target_pad_z_m=tip_z,
                           status="rejected", preapproach_jaws_m=preset[checker.jaws].tolist(), branches=[])
                result["candidates"].append(row)
                try:
                    goals = wrist_ik_goals(checker, pose, preset, plan[:3, :3] @ middle + plan[:3, 3],
                                          plan[:3, :3] @ basis, np.array([0., 0., tip_z]), limits, row, seeds=10)
                except Rejected as exc:
                    row["reason"] = str(exc)
                    continue
                for i, goal in enumerate(goals[:2]):
                    branch = dict(branch=i, terminal_arm_rad=goal[indices].tolist(), status="rejected")
                    row["branches"].append(branch)
                    floor = goal.copy()
                    floor[checker.jaws] = .0215
                    try:
                        closed, report = common_closed_jaws(checker, pose, floor, goal[checker.jaws],
                                                            pose_family=family, contact_coordinates=True)
                        branch["closure"] = {k: v for k, v in report.items() if k != "terminal_trials"}
                        if closed is None:
                            raise Rejected(report.get("reason", "no common closure"))
                        model.compute_forward_kinematics(closed)
                        palm = shelf_from_plan @ model.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
                        terminal = report["terminal_trials"][-1]["hypotheses"][0]["finger_contacts"]
                        observed = []
                        for finger in ("l_gripper_finger_link", "r_gripper_finger_link"):
                            picked = max((w for w in terminal if w["finger"] == finger and w["in_pad_axial_band"]),
                                         key=lambda w: w["depth_m"])
                            observed.append(palm[:3, :3] @ picked["palm_xyz_m"] + palm[:3, 3])
                        error = paired_witness_error(contacts, observed)
                        branch["paired_target_error_m"] = error
                        if error > .005:
                            raise Rejected("bilateral contact is not at the selected load-bearing bands")
                        route = np.asarray(connected_wrist_branch(checker, pose, preset, goal, limits, branch))
                        if np.max(abs(route[-1, indices] - goal[indices])) > 1e-6:
                            raise Rejected("connected approach does not finish at the checked open endpoint")
                        require_arm_frames(checker, start[indices], route[:, indices], branch)
                        prev = np.vstack((preset, route[:-1]))
                        for variant in family:
                            checker.place(variant, preset)
                            for q in np.stack(((prev + route) * .5, route), axis=1).reshape(-1, len(start)):
                                checker.world.set_qpos_all(q[indices])
                                if checker.world.check_collision():
                                    raise Rejected("the connected approach hits an object in an RGB-D pose hypothesis")
                        branch.update(status="geometry_checked", route_arm_rad=route[:, indices].tolist())
                        row["status"] = result["status"] = "wide_grasp_geometry_checked"
                        return result
                    except Rejected as exc:
                        branch["reason"] = str(exc)
                    finally:
                        checker.place(pose, start)
    return result
