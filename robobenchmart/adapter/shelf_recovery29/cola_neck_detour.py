"""Screen aisle-first, empty detours toward a neck-guiding left inner pad."""

from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from cola_heel_push import screen_heel_push
from cola_side_guide import guide_shifts, time_guide_segment
from cola_supported_pivot import collision_support_points
from recovery import Rejected
from screen_supported_roll_arm96 import bounded_local_ik, pad_and_arm_contacts
from shelf_arm_frames import require_arm_frames


def neck_waypoints(axis, axial_mm, retreat_mm, lift_mm):
    if axial_mm not in (18, 30, 42) or (retreat_mm, lift_mm) not in ((8, 3), (14, 5), (22, 8)):
        raise Rejected("unreviewed neck detour")
    along = dict(guide_shifts(axis, "side-neck"))[axial_mm / 1000.]
    relief = np.array([0., -retreat_mm / 1000., lift_mm / 1000.])
    return np.array([np.zeros(3), relief, relief + along, along + [0., -.003, lift_mm / 1000.]])


def measured_neck_waypoints(axis, forward, axial_mm, retreat_mm, mode):
    along = dict(guide_shifts(axis, "side-neck"))[axial_mm / 1000.]
    if mode == "reverse_tool":
        away = -np.asarray(forward, dtype=float)
        length = np.linalg.norm(away)
        if length < .9 or away[1] >= -.2 or away[2] <= .15:
            raise Rejected("measured tool reverse does not move outward and up")
        relief = retreat_mm / 1000. * away / length
        return np.array([np.zeros(3), relief, relief + along, along + [0., -.003, .006]])
    if mode == "lift_then_retreat":
        high = np.array([0., 0., .012])
        relief = high + [0., -retreat_mm / 1000., 0.]
        return np.array([np.zeros(3), high, relief, relief + along, along + [0., -.003, .006]])
    raise Rejected("unreviewed measured neck detour")


def projected_bounds(item, shelf_from_plan):
    local = collision_support_points(SimpleNamespace(shapes=item.shapes, offsets=item.shape_poses))
    m = shelf_from_plan @ item.pose.to_transformation_matrix()
    cloud = local @ m[:3, :3].T + m[:3, 3]
    return np.array([cloud.min(axis=0), cloud.max(axis=0)])


def front_clearance_waypoints(axis, forward, axial_mm, retreat_m, yaw, *, standoff_mm=3):
    along = dict(guide_shifts(axis, "side-neck"))[axial_mm / 1000.]
    away = -np.asarray(forward, dtype=float)
    if away[1] >= -.2 or away[2] <= .15 or not .004 <= retreat_m <= .15:
        raise Rejected("full shelf foreground clearance exceeds the reviewed wrist corridor")
    # Initial reverse follows the approach ray, then an aisle-parallel step leaves the selected post.
    first = away / np.linalg.norm(away) * .022
    clear = np.array([first[0], -retreat_m, first[2] + .010])
    end = along + [0., -standoff_mm / 1000., .006 if yaw == 0. else .008]
    return np.array([np.zeros(3), first, clear, clear + along, end])


def screen_neck_detours(checker, pose, model, limits, dt, *, measured_escape=False, turn_outside=False,
                        front_clearance=False, pad_alignment=False):
    from mplib.collision_detection.fcl import CollisionRequest

    q0 = checker.start.copy()
    joints, jaw = checker.indices, checker.jaws
    jlimits = np.asarray(checker.pp.joint_limits)
    fk = checker.pp.pinocchio_model
    plan = checker.scene.plan_from_slot
    req = CollisionRequest(num_max_contacts=32, enable_contact=True)
    report = dict(status="neck_detours_screened", candidates=[], issued_commands=0,
                  measured_escape=measured_escape, turn_outside=turn_outside,
                  front_clearance=front_clearance, pad_alignment=pad_alignment)

    def palm(q):
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    base = palm(q0)
    shelf_from_plan = np.linalg.inv(plan)
    aisle = None
    if front_clearance or pad_alignment:
        target = [obj for name, obj in checker.scene.obstacles if "mixed_shelf" in name and name.endswith("_105")]
        if len(target) != 1:
            raise Rejected("archived neck blocker is not a unique collision object")
        checker.place(pose, q0)
        palm_objects = [obj for obj in checker.pp.robot.get_fcl_model().get_collision_objects()
                        if obj.name in ("gripper_link", "l_gripper_finger_link", "r_gripper_finger_link")]
        if len(palm_objects) != 3:
            raise Rejected("cannot read all three gripper collision bodies")
        post = projected_bounds(target[0], shelf_from_plan)
        palm_y = max(projected_bounds(obj, shelf_from_plan)[1, 1] for obj in palm_objects)
        aisle = float(max(.024, palm_y - post[0, 1] + .008))
        report["obstacle_clearance"] = dict(post_bounds_shelf_m=post.tolist(), start_gripper_rearmost_y_m=float(palm_y),
                                            required_exterior_retreat_y_m=aisle)

    def clean(q, row, *, aperture_family=False):
        for width in ((-.00010, 0., .00010) if aperture_family else (0.,)):
            sample = q.copy()
            sample[jaw] += width
            tip = palm(sample)
            for x in (0., -.001, .001):
                target = pose.copy()
                target[0, 3] += x
                obs = []
                try:
                    pad_and_arm_contacts(checker, target, sample, tip, req, evidence=obs)
                except Rejected:
                    row["collision_witness"] = [
                        dict(pair=sorted((c.link_name1, c.link_name2)), depth_m=float(p.penetration_depth),
                             point_shelf_m=(shelf_from_plan[:3, :3] @ p.pos + shelf_from_plan[:3, 3]).tolist(),
                             normal_shelf=(shelf_from_plan[:3, :3] @ p.normal).tolist())
                        for c in checker.world.check_collision(req) for p in c.res.get_contacts()
                    ][:6]
                    raise
                if obs:
                    row["pad_contact_witness"] = obs
                    raise Rejected("empty neck transit would touch the target")
                row["empty_checks"] += 1

    if pad_alignment:
        setups = [(18, 0, "clear_post_front", 12., pitch, gap)
                  for pitch, gap in product((-10., 0., 10.), (35, 42, 49))]
    elif front_clearance:
        setups = [(n, 0, "clear_post_front", yaw, 0., 3) for n, yaw in product((18, 30, 42), (0., -12., 12.))]
    elif turn_outside:
        setups = [(n, r, "reverse_tool", yaw, 0., 3)
                  for n, r, yaw in product((18, 30, 42), (36, 50), (-12., 12.))]
    elif measured_escape:
        setups = [(n, r, mode, 0., 0., 3) for n, r, mode in product((18, 30, 42), (14, 22),
                                                           ("reverse_tool", "lift_then_retreat"))]
    else:
        setups = [(n, r, height, 0., 0., 3) for n, (r, height) in product((18, 30, 42), ((8, 3), (14, 5), (22, 8)))]
    for neck, retreat, lift, yaw, pitch, standoff in setups:
        row = dict(neck_offset_mm=neck, retreat_mm=retreat, lift_or_escape=lift, wrist_yaw_deg=yaw,
                   wrist_pitch_deg=pitch, reentry_standoff_mm=standoff,
                   status="rejected", empty_checks=0)
        report["candidates"].append(row)
        try:
            if front_clearance or pad_alignment:
                forward = (shelf_from_plan @ base)[:3, 2]
                offsets = front_clearance_waypoints(pose[:3, 2], forward, neck, aisle, yaw, standoff_mm=standoff)
            elif measured_escape or turn_outside:
                forward = (np.linalg.inv(plan) @ base)[:3, 2]
                offsets = measured_neck_waypoints(pose[:3, 2], forward, neck, retreat, lift)
            else:
                offsets = neck_waypoints(pose[:3, 2], neck, retreat, lift)
            path = [q0]
            names = ("retreat_to_aisle", "slide_toward_neck", "partial_reentry")
            if front_clearance or pad_alignment:
                names = ("reverse_tool", "outside_post_front", "slide_toward_neck", "partial_reentry")
            elif len(offsets) == 5:
                names = ("lift_in_place", *names)
            axis = plan[:3, 2]
            for phase, u, v in zip(names, offsets, offsets[1:]):
                row["last_phase"] = phase
                count = int(np.ceil(np.linalg.norm(v - u) / .003))
                for k, point in enumerate(np.linspace(u, v, count + 1)[1:], 1):
                    goal = base.copy()
                    goal[:3, 3] += plan[:3, :3] @ point
                    turn = 0. if phase in ("lift_in_place", "retreat_to_aisle", "reverse_tool", "outside_post_front") else (
                        yaw * k / count if phase == "slide_toward_neck" else yaw)
                    goal[:3, :3] = Rotation.from_rotvec(np.deg2rad(turn) * axis).as_matrix() @ goal[:3, :3]
                    if phase == "partial_reentry":
                        goal[:3, :3] = goal[:3, :3] @ Rotation.from_euler("y", pitch * k / count,
                                                                         degrees=True).as_matrix()
                    row["checked_offset_shelf_m"] = point.tolist()
                    q, fit = bounded_local_ik(palm, goal, path[-1], joints, jlimits)
                    row["last_ik"] = fit
                    if q is None or fit["position_error_m"] > .00018 or fit["angle_error_deg"] > .15:
                        raise Rejected("detour loses the measured wrist branch")
                    clean((path[-1] + q) * .5, row)
                    clean(q, row)
                    path.append(q)
            row["last_phase"] = "left_pad"
            checker.start = path[-1].copy()
            screen_heel_push(checker, pose, model, limits, dt, row.setdefault("pad", {}), neck_side=True)
            checked = np.vstack((q0, *[time_guide_segment(a, b, joints, jaw, dt)
                                        for a, b in zip(path[:-1], path[1:])]))
            series = np.vstack((q0, checked, checked[-1]))[:, joints]
            v = float(np.max(abs(np.diff(series, axis=0))) / dt)
            a = float(np.max(abs(np.diff(series, n=2, axis=0))) / dt**2)
            if v > .09 or a > .25 or len(checked) > 380:
                raise Rejected("retimed neck transit exceeds the reviewed dynamic or command budget")
            row["last_phase"] = "timed_empty"
            row["timing"] = dict(commands=len(checked)-1, max_speed_rad_s=v, max_accel_rad_s2=a)
            require_arm_frames(checker, checked[0, joints], checked[1:, joints], row)
            for x, y in zip(checked[:-1], checked[1:]):
                clean((x + y) * .5, row, aperture_family=True)
                clean(y, row, aperture_family=True)
            row.update(status="neck_detour_left_pad_checked", terminal_arm_rad=checked[-1, joints].tolist(),
                       arm_path_rad=checked[:, joints].tolist())
            report["status"] = "neck_detour_geometry_verified"
        except Rejected as exc:
            row["reason"] = str(exc)
        finally:
            checker.start = q0.copy()
            checker.place(pose, q0)
    return report
