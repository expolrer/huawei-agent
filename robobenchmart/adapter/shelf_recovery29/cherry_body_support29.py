"""Dry-screen a body contact that can lever a visually localized can on its deck."""

from itertools import chain, product

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_visual_retarget29 import connected_wrist_branch, palm_matrix, translated_prefix, wrist_ik_goals
from dataset_station import as_array
from recovery import Rejected


UP = np.array([0., 0., 1.])
AISLE = np.array([0., -1., 0.])


def righting_axis(pose):
    direction = np.cross(pose[:3, 2], UP)
    length = np.linalg.norm(direction)
    if length < .98:
        raise Rejected("the body-lever check applies only to a near-horizontal can")
    return direction / length


def ideal_support_set(pose, surface):
    """Low body points immediately after a small positive rotation, in the original pose."""
    axis = righting_axis(pose)
    placed = (pose[:3, :3] @ surface.T).T
    rotated = Rotation.from_rotvec(np.deg2rad(1.) * axis).apply(placed)
    z = rotated @ UP
    return placed[z <= z.min() + .00025] + pose[:3, 3]


def righting_lever(point, direction, supports, axis):
    return float((np.cross(point - supports, direction) @ axis).min())


def body_proposals(pose, model, supports, *, raised_palm=False):
    axis = pose[:3, 2]
    pivot_axis = righting_axis(pose)
    front = AISLE - axis * (AISLE @ axis)
    front /= np.linalg.norm(front)
    down = np.cross(front, axis)
    if down @ UP > 0:
        down = -down
    poses = (product((.70, .83), (12.,), (-24.,), (8., 18.)) if raised_palm else
             product((.70, .83), (12., 23.), (-24., 0., 24.), (None,)))
    for height_fraction, dip, yaw, down_pitch in poses:
        h = height_fraction * model.z[-1]
        angle = np.deg2rad(dip)
        outward = np.cos(angle) * front + np.sin(angle) * down
        aim = pose[:3, 3] + h * axis + np.interp(h, model.z, model.radius) * outward
        drive = -outward
        lever = righting_lever(aim, drive, supports, pivot_axis)
        if lever < .006:
            continue
        # Choose wrist clocking separately from the direction of contact.
        forward = Rotation.from_rotvec(np.deg2rad(yaw) * UP).apply(drive)
        if down_pitch is not None:
            horizontal = forward - (forward @ UP) * UP
            horizontal /= np.linalg.norm(horizontal)
            angle = np.deg2rad(down_pitch)
            forward = np.cos(angle) * horizontal - np.sin(angle) * UP
        closing = np.cross(forward, UP)
        closing /= np.linalg.norm(closing)
        basis = np.column_stack((np.cross(closing, forward), closing, forward))
        yield dict(aim=aim, drive=drive, orientation=basis, precontact=aim - .006 * drive,
                   height_fraction=height_fraction, dip_deg=dip, yaw_deg=yaw, wrist_down_deg=down_pitch,
                   predicted_lever_m=lever)


def contact_witness(point, normal, drive, pose, supports, height, depth, tip_z):
    normal = np.asarray(normal, dtype=float)
    axis = pose[:3, 2]
    offset = point - pose[:3, 3]
    h = float(offset @ axis)
    radial = offset - h * axis
    outward = radial / max(np.linalg.norm(radial), 1e-12)
    raw_normal = normal if normal @ outward >= 0. else -normal
    inward = -raw_normal
    lever = righting_lever(point, inward, supports, righting_axis(pose))
    evidence = dict(depth_m=depth, tip_z_m=tip_z, axial_fraction=h / height,
                    upward_normal=float(inward @ UP), drive_alignment=float(inward @ drive),
                    minimum_righting_lever_m=lever, contact_shelf_m=point.tolist())
    accepted = (0. <= depth <= .00065 and .028 <= tip_z <= .032
                and .59 <= h / height <= .91 and abs(raw_normal @ axis) <= .24
                and inward @ UP >= .12 and inward @ drive >= .55 and lever >= .006)
    return evidence, accepted


def first_body_touch(checker, pose, route, side, drive, request, height, surface):
    joint_fk = checker.pp.pinocchio_model
    shelf_from_plan = np.linalg.inv(checker.scene.plan_from_slot)
    supports = ideal_support_set(pose, surface)
    for i, q in enumerate(route):
        if i == 0:
            checker.place(pose, q)
        else:
            checker.world.set_qpos_all(q[checker.indices])
        collisions = checker.world.check_collision(request)
        if not collisions:
            continue
        joint_fk.compute_forward_kinematics(q)
        palm_from_plan = joint_fk.get_link_pose(checker.pp.move_group_link_id).inv().to_transformation_matrix()
        points = []
        for hit in collisions:
            pair = {hit.link_name1, hit.link_name2}
            if pair != {side, checker.label}:
                return dict(status="unexpected_contact", sample=i, pair=sorted(pair))
            for c in hit.res.get_contacts():
                p = np.asarray(c.pos)
                n = np.asarray(c.normal)
                if not np.isfinite(np.r_[p, n, c.penetration_depth]).all():
                    return dict(status="nonfinite_contact", sample=i)
                point = shelf_from_plan[:3, :3] @ p + shelf_from_plan[:3, 3]
                normal = shelf_from_plan[:3, :3] @ n
                tip_z = float((palm_from_plan[:3, :3] @ p + palm_from_plan[:3, 3])[2])
                points.append(contact_witness(point, normal, drive, pose, supports, height,
                                              float(c.penetration_depth), tip_z))
        allowed = i > 0 and points and all(pair[1] for pair in points)
        return dict(status="body_first_touch" if allowed else "body_touch_rejected",
                    sample=i, witnesses=[pair[0] for pair in points])
    return dict(status="no_contact")


def vertical_touch_correction(row):
    witnesses = [w for b in row["branches"] for w in b.get("nominal_touch", {}).get("witnesses", [])]
    if not witnesses or not all(w["upward_normal"] < 0. for w in witnesses):
        raise Rejected("no consistent high first-contact witness for a lower stand-off")
    correction = float(np.median([w["contact_shelf_m"][2] for w in witnesses]) - row["aim"][2])
    if not .006 <= correction <= .012:
        raise Rejected("observed first-contact bias is outside the bounded adjustment")
    return correction


def corrected_raised_stances(poses, feedback, *, full_only=False):
    for p in poses:
        matches = [r for r in feedback["candidates"]
                   if (r["height_fraction"], r["wrist_down_deg"]) == (p["height_fraction"], p["wrist_down_deg"])
                   and np.allclose(r["aim"], p["aim"], atol=1e-9, rtol=0.)]
        if len(matches) != 1 or matches[0].get("stand_off_ik") != "Success":
            continue
        correction = vertical_touch_correction(matches[0])
        for ratio in ((1.,) if full_only else (.65, 1.)):
            yield dict(p, precontact=p["precontact"] - ratio * correction * UP,
                       height_correction_m=-ratio * correction)


def screen_body_support(checker, pose, family, model, *, progress=None, raised_palm=False, feedback=None,
                        station_start=None):
    from mplib.collision_detection.fcl import CollisionRequest

    start = checker.start.copy()
    connector_start = start if station_start is None else station_start
    plan = checker.scene.plan_from_slot
    rot = plan[:3, :3]
    joints = checker.b.agent.robot.get_active_joints()[4:]
    limits = np.stack([as_array(joints[i].get_limits())[0] for i in checker.indices])
    surface = model.support_points(96)
    supports = ideal_support_set(pose, surface)
    height = float(model.z[-1])
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    report = dict(status="no_checked_body_support_contact", geometry_only=True,
                  pivot_assumption="catalog low set after one degree, not a measured hinge",
                  support_points=len(supports), candidates=[], pose_hypotheses=len(family),
                  arm_commands=0, contact_commands=0, raised_palm=raised_palm,
                  ik_seeds=8 if raised_palm else 28, high_contact_feedback=feedback is not None,
                  connector_origin="dataset_station" if station_start is not None else "archived_standoff")
    sides = (1.,) if raised_palm else (1., -1.)
    poses = body_proposals(pose, model, supports, raised_palm=raised_palm)
    if feedback is not None:
        poses = corrected_raised_stances(poses, feedback, full_only=station_start is not None)
    for p, sign in product(poses, sides):
        side = "r_gripper_finger_link" if sign > 0. else "l_gripper_finger_link"
        jaw = checker.jaws[1 if sign > 0. else 0]
        tip_local = np.array([0., sign * (start[jaw] + .00685), .031])
        row = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in p.items()}
        row.update(finger=side, branches=[], stage="stand_off_ik")
        report["candidates"].append(row)
        if progress:
            progress(report)
        try:
            goals = wrist_ik_goals(checker, pose, start, rot @ p["precontact"] + plan[:3, 3],
                                   rot @ p["orientation"], tip_local, limits, row, seeds=report["ik_seeds"])
            for i, q in enumerate(goals[:2]):
                row_i = dict(branch=i, stage="nominal_contact")
                row["branches"].append(row_i)
                if progress:
                    progress(report)
                try:
                    route = []
                    continuation = chain((q,), translated_prefix(checker, q, rot @ p["drive"] * .008,
                                                                  limits, .000075))

                    def trace():
                        for sample in continuation:
                            route.append(sample)
                            yield sample

                    row_i["nominal_touch"] = first_body_touch(checker, pose, trace(), side, p["drive"],
                                                              request, height, surface)
                    if row_i["nominal_touch"]["status"] != "body_first_touch":
                        row_i["stage"] = "rejected"
                        continue
                    route.extend(continuation)
                    row_i["stage"] = "nominal_connector"
                    if progress:
                        progress(report)
                    prefix = connected_wrist_branch(checker, pose, connector_start, q, limits, row_i)
                    row_i.update(stage="pose_family", verified_hypotheses=0)
                    if progress:
                        progress(report)
                    for index, variant in enumerate(family):
                        checker.place(variant, connector_start)
                        for node in prefix:
                            checker.world.set_qpos_all(node[checker.indices])
                            if checker.world.check_collision():
                                row_i["first_failed_hypothesis"] = dict(index=index, status="connector_collision")
                                raise Rejected(f"connector collision at visual hypothesis {index}")
                        touch = first_body_touch(checker, variant, route, side, p["drive"], request,
                                                 height, surface)
                        if touch["status"] != "body_first_touch":
                            row_i["first_failed_hypothesis"] = dict(index=index, **touch)
                            raise Rejected("contact failed across the visual pose family")
                        row_i["verified_hypotheses"] = index + 1
                        if progress and (index + 1) % 10 == 0:
                            progress(report)
                    report["status"] = "dry_body_support_contact_checked"
                    row_i.update(stage="checked", ticks_checked_for_all_poses=len(prefix))
                    break
                except Rejected as exc:
                    row_i["stage"] = "rejected"
                    row_i["reason"] = str(exc)
        except Rejected as exc:
            row["reason"] = str(exc)
        finally:
            row["stage"] = "complete"
            checker.start = start
            checker.place(pose, start)
            if progress:
                progress(report)
        if report["status"] == "dry_body_support_contact_checked":
            break
    return report
