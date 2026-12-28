"""Find an in-plane neck-exposing motion before attempting to lift the bottle."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_supported_roll29 import supported_roll_commands
from cola_contact_torque import radial_contact_load
from cola_supported_pivot import blocked_contacts, check_payload_path, verify_deck_faces
from full_shelf_recipe_close96 import solve_palm_translation
from recovery import Rejected
from screen_supported_roll_arm96 import check_support_envelope, pad_and_arm_contacts, slot_geometry


def angle_to_aisle_sign(pose):
    """Positive iff rotating about shelf +Z initially moves the bottle neck toward -Y."""
    step = float(np.cross([0., 0., 1.], pose[:3, 2]) @ np.array([0., -1., 0.]))
    if abs(step) < .35:
        raise Rejected("bottle neck is not sufficiently lateral for the planar turn")
    return 1. if step > 0. else -1.


def measured_planar_turn(before, after):
    rel = after[:3, :3] @ before[:3, :3].T
    return float(np.rad2deg(np.arctan2(rel[1, 0] - rel[0, 1], rel[0, 0] + rel[1, 1])))


def measured_neck_turn(before, after):
    a, b = before[:2, 2], after[:2, 2]
    if min(np.linalg.norm(a), np.linalg.norm(b)) < .9:
        raise Rejected("cannot measure planar yaw when the bottle axis has left the support plane")
    return float(np.rad2deg(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)))


def planar_pose(start, height, degrees, anchor_fraction, along_m=0., aisle_m=0.):
    turn = Rotation.from_euler("z", degrees, degrees=True).as_matrix()
    pivot = start[:3, 3] + anchor_fraction * height * start[:3, 2]
    out = start.copy()
    out[:3, :3] = turn @ start[:3, :3]
    out[:3, 3] = pivot + turn @ (start[:3, 3] - pivot) + [along_m, -aisle_m, 0.]
    return out


def screen_neck_staging(checker, package, model, limits):
    """Try continuous translations and rotations about different physical parts of the bottle."""
    h = float(model.z[-1])
    skin = model.support_points(144)
    sign = angle_to_aisle_sign(package)
    neck = package[:3, 3] + .90 * h * package[:3, 2]
    rows = []
    for pivot in (.10, .30, .65, .85):
        for x, y in ((0., 0.), (.006, 0.), (-.006, 0.), (0., .006)):
            row = dict(pivot_fraction=pivot, initial_translation_m=[x, -y, 0.], status="unverified", gate={})
            rows.append(row)
            path = np.asarray([planar_pose(package, h, 0., pivot, u*x, u*y) for u in np.linspace(0., 1., 13)])
            if not check_payload_path(checker, package, path, skin, limits, row["gate"], deck_faces_only=True):
                row["status"] = "initial_translation_rejected"
                continue
            translated = path[-1]
            row["maximum_checked_turn_deg"] = 0.
            row["aisle_neck_gain_m"] = float(neck[1] - (translated[:3, 3] + .90 * h * translated[:3, 2])[1])
            for degrees in np.arange(.5, 24.5, .5):
                goal = planar_pose(translated, h, sign * degrees, pivot)
                if not check_payload_path(checker, translated, goal[None], skin, limits, row["gate"],
                                          deck_faces_only=True):
                    row.update(status="turn_blocked", first_blocked_deg=float(degrees))
                    break
                row["maximum_checked_turn_deg"] = float(degrees)
                row["aisle_neck_gain_m"] = float(neck[1] - (goal[:3, 3] + .90 * h * goal[:3, 2])[1])
                row["terminal_shelf_pose"] = goal.tolist()
            else:
                row["status"] = "turn_grid_complete"
    accepted = [r for r in rows if r.get("maximum_checked_turn_deg", 0.) > 0.]
    accepted.sort(key=lambda r: r["aisle_neck_gain_m"], reverse=True)
    return dict(status="planar_bottle_staging_envelope_checked", arm_commands=0, cases=rows, best=accepted[:3],
                yaw_sign=sign)


def screen_held_planar_seed(checker, model, held, limits, dt, *, check_commands):
    """Use the measured bilateral grasp to screen a tangential-Z yaw and a targeted side push."""
    from mplib.collision_detection.fcl import CollisionRequest

    s = checker.start.copy()
    idx = checker.indices
    fk = checker.pp.pinocchio_model
    up = np.array([0., 0., 1.])
    frame = checker.scene.plan_from_slot
    shelf_from_plan = np.linalg.inv(frame)
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    surface = model.support_points(144)
    height = float(model.z[-1])
    sign = angle_to_aisle_sign(held)
    report = dict(status="held_planar_seed_not_admitted", arm_commands=0, cases=[], yaw_sign=sign)

    def palm(q):
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    center = held[:3, 3] + .5 * height * held[:3, 2]
    start_tip = palm(s)
    palm_shelf = shelf_from_plan @ start_tip
    rows = []
    pad_and_arm_contacts(checker, held, s, start_tip, request, evidence=rows)
    witnesses = []
    for side in ("l_gripper_finger_link", "r_gripper_finger_link"):
        local = [w for w in rows if w["in_pad_axial_band"] and w["finger"] == side]
        if not local:
            raise Rejected("held planar seed needs both original inner pads")
        selected = max(local, key=lambda item: item["depth_m"])
        point = palm_shelf[:3, :3] @ selected["palm_xyz_m"] + palm_shelf[:3, 3]
        normal = radial_contact_load(point, held, model)
        direction = normal.copy()
        direction[2] = 0.
        direction /= np.linalg.norm(direction)
        lever = sign * float(np.cross(point - center, direction)[2])
        witnesses.append(dict(side=side, point_shelf_m=point.tolist(), push_direction_shelf=direction.tolist(),
                              intended_yaw_lever_m=lever))
    report["pad_witnesses"] = witnesses
    preferred = max(witnesses, key=lambda item: item["intended_yaw_lever_m"])
    driver = np.array(preferred["push_direction_shelf"])
    variants = [("centered_yaw", 0., .12), ("centered_yaw", 0., .24)]
    if preferred["intended_yaw_lever_m"] > .001:
        variants += [("pad_normal_toward_aisle", m, angle) for m, angle in product((.00008, .00016), (0., .12))]
    for mode, push, degrees in variants:
        r = dict(mode=mode, push_m=push, yaw_deg=sign * degrees, checked_samples=0)
        report["cases"].append(r)
        try:
            theta = np.deg2rad(degrees) * sign
            offset = palm_shelf[:3, 3] - center
            delta = Rotation.from_rotvec(theta * up).apply(offset) - offset + push * driver
            final = s[idx] + solve_palm_translation(checker, frame[:3, :3] @ delta, joint_step_max=.005,
                                                      delta_rotation=frame[:3, :3] @ (theta * up))
            bounds = np.asarray(checker.pp.joint_limits)[idx]
            if np.any(final < bounds[:, 0]) or np.any(final > bounds[:, 1]):
                raise Rejected("planar start exceeds arm travel")
            geometry = r["arm_geometry"] = dict(arm_path_rad=np.stack((s[idx], final)).tolist())
            check_commands(checker, geometry, dt)
            commands = np.vstack((s[idx], supported_roll_commands(np.array(geometry["arm_path_rad"]))))
            mids = .5 * (commands[1:] + commands[:-1])
            probes = np.vstack((commands[:1], np.stack((mids, commands[1:]), axis=1).reshape(-1, 7)))
            for k, arm in enumerate(probes):
                q = s.copy()
                q[idx] = arm
                tip = palm(q)
                step = k / (len(probes) - 1)
                for x, speed in product((-.001, 0., .001), (0., .5, 1.)):
                    candidate = planar_pose(held, height, sign * .16 * speed * step, .50)
                    candidate[:3, 3] += [x, 0., 0.]
                    candidate[:2, 3] += push * speed * step * driver[:2]
                    r["last_check"] = dict(index=k, x_m=x, follow=speed)
                    check_support_envelope(candidate, surface, limits)
                    if slot_geometry(checker, candidate):
                        contacts = blocked_contacts(checker.scene, candidate, sample_limit=None)
                        if not contacts:
                            raise Rejected("unreadable deck surface at planar start")
                        verify_deck_faces(contacts, limits[0])
                    pads, depth = pad_and_arm_contacts(checker, candidate, q, tip, request)
                    if len(pads) != 2 or depth > .00065:
                        raise Rejected("planar start does not preserve both shallow inner pads")
                    r["checked_samples"] += 1
            r["status"] = "geometry_checked"
            report["status"] = "held_planar_seed_geometry_checked"
        except Rejected as exc:
            r.update(status="geometry_rejected", reason=str(exc))
        finally:
            checker.place(held, s)
    return report
