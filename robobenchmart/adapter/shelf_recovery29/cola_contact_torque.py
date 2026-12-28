"""Screen contact directions that can apply a righting moment from a verified bilateral hold."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import FINGERS
from cherry_body_support29 import ideal_support_set, righting_axis, righting_lever
from cherry_supported_roll29 import supported_roll_commands
from cola_supported_pivot import blocked_contacts, verify_deck_faces
from full_shelf_recipe_close96 import solve_palm_translation
from full_shelf_recovery_probe import matrix
from recovery import Rejected
from screen_supported_roll_arm96 import check_support_envelope, pad_and_arm_contacts, slot_geometry


def radial_contact_load(point, pose, model):
    axis = pose[:3, 2]
    offset = point - pose[:3, 3]
    axial = float(offset @ axis)
    radial = offset - axial * axis
    norm = np.linalg.norm(radial)
    if norm < .005:
        raise Rejected("contact point is too close to the bottle axis")
    dz = .001
    slope = (np.interp(axial + dz, model.z, model.radius) - np.interp(axial - dz, model.z, model.radius)) / (2. * dz)
    inward = -radial / norm + slope * axis
    return inward / np.linalg.norm(inward)


def supported_response(pose, surface, radians):
    points = surface @ pose[:3, :3].T + pose[:3, 3]
    anchor = ideal_support_set(pose, surface).mean(axis=0)
    roll = Rotation.from_rotvec(righting_axis(pose) * radians).as_matrix()
    result = pose.copy()
    result[:3, :3] = roll @ pose[:3, :3]
    result[:3, 3] = anchor + roll @ (pose[:3, 3] - anchor)
    result[2, 3] += points[:, 2].min() - (surface @ result[2, :3] + result[2, 3]).min()
    return result


def gravity_against_righting(com, gravity_force, supports, axis):
    torque = np.cross(com - supports, gravity_force) @ axis
    return np.maximum(-torque, 0.)


def cone_torque_lever(moment_axis, inward, friction):
    a = float(moment_axis @ inward)
    radius = np.linalg.norm(moment_axis)
    if radius <= 1e-12:
        return 0.
    boundary = np.sqrt(1. + friction**2)
    if a >= radius / boundary:
        return float(radius)
    return max(0., float((a + friction * np.sqrt(max(0., radius**2 - a**2))) / boundary))


def scan_contact_moment_bands(held, model, support, turning_axis, opposing, limit):
    """Return optimistic moment limits before imposing finger geometry or arm reach."""
    axis = held[:3, 2]
    up = np.array([0., 0., 1.]) - axis * axis[2]
    up /= np.linalg.norm(up)
    across = np.cross(axis, up)
    options = []
    for fraction, degrees in product(np.arange(.25, 1., .05), range(0, 180, 15)):
        h = float(fraction * model.z[-1])
        radius = float(np.interp(h, model.z, model.radius))
        theta = np.deg2rad(degrees)
        radial = np.cos(theta) * up + np.sin(theta) * across
        center = held[:3, 3] + h * axis
        pair = [center + i * radius * radial for i in (-1., 1.)]
        if min(point[2] for point in pair) < support[2] + .001:
            continue
        forces = [radial_contact_load(point, held, model) for point in pair]
        axes = [np.cross(turning_axis, point - support) for point in pair]
        upper = [limit * sum(cone_torque_lever(g, n, mu) for g, n in zip(axes, forces))
                 for mu in (0., .5, 1.)]
        ideal = limit * sum(np.linalg.norm(g) for g in axes)
        options.append(dict(axial_fraction=float(fraction), opposition_deg=degrees, point_shelf_m=[p.tolist() for p in pair],
                            torque_bound_nm=upper, unrestricted_nm=float(ideal)))
    options.sort(key=lambda option: option["torque_bound_nm"][-1], reverse=True)
    return dict(friction_grid=[0., .5, 1.], viable_pairs=[sum(bool(x["torque_bound_nm"][i] >= opposing) for x in options)
                                                        for i in range(3)], pair_count=len(options),
                ideal_force_pairs=sum(bool(x["unrestricted_nm"] >= opposing) for x in options),
                best_candidates=options[:8])


def radial_roll_pose(start, surface, radians, follow):
    axis = start[:3, 2]
    if abs(axis[2]) > .05 or not 0. <= follow <= 1. or abs(radians) > np.pi / 2. + 1e-6:
        raise Rejected("support relocation requires a shallow axial roll")
    low = (surface @ start[2, :3]).min()
    radius = -float(low)
    if not .005 <= radius <= .08:
        raise Rejected("axial support radius is not within the bottle hull")
    out = start.copy()
    out[:3, :3] = Rotation.from_rotvec(radians * axis).as_matrix() @ start[:3, :3]
    out[:3, 3] += np.cross(axis, [0., 0., 1.]) * radians * radius * follow
    out[2, 3] += low - (surface @ out[2, :3]).min()
    return out


def scan_axial_support(checker, body, points, center, force, limits, geometry_pose):
    """Recheck natural support points as the real collision hull is clocked about its own axis."""
    axis = righting_axis(body)
    cm_local = (center - body[:3, 3]) @ body[:3, :3]
    rows = []
    for sign in (-1, 1):
        checked = True
        for degrees in range(0, 91, 5):
            radians = sign * np.deg2rad(degrees)
            torques = []
            row = dict(clock_deg=sign * degrees, hypotheses=[], geometric_route=checked)
            for follow in (0., .5, 1.):
                rolled = radial_roll_pose(body, points, radians, follow)
                cm = rolled[:3, :3] @ cm_local + rolled[:3, 3]
                support = ideal_support_set(rolled, points)
                opposing = gravity_against_righting(cm, force, support, axis)
                record = dict(follow=follow, resisting_nm=opposing.tolist(), support_shelf_m=support.tolist())
                if checked:
                    # Transport the verified geometric frame by the same rigid transform as the hull.
                    visual = rolled @ np.linalg.solve(body, geometry_pose)
                    try:
                        record["support_margin_m"] = check_support_envelope(rolled, points, limits)
                        hits = slot_geometry(checker, visual)
                        if hits:
                            faces = blocked_contacts(checker.scene, visual, sample_limit=None)
                            if not faces:
                                raise Rejected("axial roll has unresolved fixture contact")
                            verify_deck_faces(faces, limits[0])
                    except Rejected as exc:
                        record["reason"] = str(exc)
                        row["geometric_route"] = False
                row["hypotheses"].append(record)
                torques.extend(opposing.tolist())
            checked = row["geometric_route"]
            row["min_resisting_nm"] = min(torques)
            row["max_resisting_nm"] = max(torques)
            rows.append(row)
    valid = [row for row in rows if row["geometric_route"]]
    return dict(upper_bound_only=True, checked_routes=len(valid), cases=rows,
                minimum_worst_resisting_nm=min((r["max_resisting_nm"] for r in valid), default=None))


def scan_staggered_bands(held, model, support, axis, opposing, cap, *, minimum_gap=None):
    """Optimistic asymmetric pair test with a finite aperture and opposing normals."""
    long = held[:3, 2]
    top = np.array([0., 0., 1.]) - long * long[2]
    top /= np.linalg.norm(top)
    side = np.cross(long, top)
    choices = []
    for fraction, offset_m, theta, stagger in product(np.arange(.60, 1., .05), (-.020, -.010, .010, .020),
                                                      range(0, 360, 15), (-35, -20, 0, 20, 35)):
        t = np.deg2rad([theta, theta + 180 + stagger])
        h = np.asarray([fraction * model.z[-1] - .5 * offset_m, fraction * model.z[-1] + .5 * offset_m])
        if h.min() < .05 or h.max() > model.z[-1] - .002:
            continue
        r = np.interp(h, model.z, model.radius)
        p = held[:3, 3] + h[:, None] * long + r[:, None] * (np.cos(t)[:, None] * top + np.sin(t)[:, None] * side)
        aperture = float(np.linalg.norm(p[1] - p[0]))
        if p[:, 2].min() < support[2] + .001 or not .025 <= aperture <= .088:
            continue
        normals = [radial_contact_load(point, held, model) for point in p]
        if normals[0] @ normals[1] > -.50:
            continue
        direction = (p[1] - p[0]) / aperture
        if normals[0] @ direction < .65 or normals[1] @ -direction < .65:
            continue
        axes = np.cross(axis, p - support)
        values = [cap * sum(cone_torque_lever(g, n, mu) for g, n in zip(axes, normals)) for mu in (0., .5, 1.)]
        choices.append(dict(contact_shelf_m=p.tolist(), axial_height_m=h.tolist(), aperture_m=aperture,
                            predicted_friction_torque_nm=values))
    choices.sort(key=lambda r: r["predicted_friction_torque_nm"][-1], reverse=True)
    out = dict(friction_grid=[0., .5, 1.], pair_count=len(choices),
               viable_pairs=[sum(bool(r["predicted_friction_torque_nm"][i] >= opposing) for r in choices) for i in range(3)],
               optimistic_feasible=[row for row in choices if row["predicted_friction_torque_nm"][-1] >= opposing],
               best_candidates=choices[:8])
    if minimum_gap is not None:
        usable = [r for r in choices if r["aperture_m"] >= minimum_gap]
        out["above_gap_pair_count"] = len(usable)
        out["force_frontier_by_friction"] = []
        for i, mu in enumerate((0., .5, 1.)):
            order = sorted(usable, key=lambda r: r["predicted_friction_torque_nm"][i], reverse=True)
            if not order or order[0]["predicted_friction_torque_nm"][i] <= 1e-9:
                continue
            r = order[0]
            lower_bound = float(cap * opposing / r["predicted_friction_torque_nm"][i])
            out["force_frontier_by_friction"].append(dict(friction=mu, optimistic_force_per_pad_n=lower_bound,
                                                         best_candidate=r, second_best=order[1:4]))
    return out


def finger_gap_along_y(a, b):
    lo, hi = sorted((np.asarray(a, dtype=float), np.asarray(b, dtype=float)), key=np.mean)
    return float(hi.min() - lo.max())


def minimum_gripper_gap(checker, *, jaw_m=.020):
    """Project the collision geometry of the two fingers along the closing axis."""
    from sapien.physx import PhysxCollisionShapeBox, PhysxCollisionShapeConvexMesh

    robot = checker.b.agent.robot
    fk = checker.pp.pinocchio_model
    labels = list(fk.get_link_names())
    q = checker.start.copy()
    if not .020 <= jaw_m <= .050:
        raise ValueError("projected jaw gap requires the reviewed controller range")
    q[checker.jaws] = jaw_m
    fk.compute_forward_kinematics(q)
    palm_from_plan = np.linalg.inv(fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix())
    sampled = []
    for name in sorted(FINGERS):
        link, = [link for link in robot.get_links() if link.name == name]
        entity, = link._objs
        parent = palm_from_plan @ fk.get_link_pose(labels.index(name)).to_transformation_matrix()
        cloud = []
        for shape in entity.collision_shapes:
            if isinstance(shape, PhysxCollisionShapeBox):
                local = np.asarray(list(product((-1., 1.), repeat=3))) * shape.half_size
            elif isinstance(shape, PhysxCollisionShapeConvexMesh):
                local = np.asarray(shape.vertices) * np.asarray(shape.scale)
            else:
                raise Rejected(f"unsupported collision shape for the gripper aperture: {type(shape).__name__}")
            palm_from_shape = parent @ shape.local_pose.to_transformation_matrix()
            cloud.append(local @ palm_from_shape[:3, :3].T + palm_from_shape[:3, 3])
        sampled.append(np.concatenate(cloud)[:, 1])
    return finger_gap_along_y(*sampled)


def offline_righting_budget(env, target, shelf, witness, held, model, *, checker=None, analysis=None):
    """Compare static moment about the collision hull's support points; no control uses this result."""
    from sapien.physx import PhysxCollisionShapeConvexMesh, PhysxRigidDynamicComponent

    entity, = target._objs
    rigid = entity.find_component_by_type(PhysxRigidDynamicComponent)
    shape, = rigid.collision_shapes
    if not isinstance(shape, PhysxCollisionShapeConvexMesh):
        raise ValueError("moment audit requires the verified one-part target collision hull")
    shelf_from_world = np.linalg.inv(matrix(shelf))
    body = shelf_from_world @ matrix(target)
    center = (body @ rigid.cmass_local_pose.to_transformation_matrix())[:3, 3]
    mesh = np.asarray(shape.vertices, dtype=float) * np.asarray(shape.scale, dtype=float)
    tf = shape.local_pose.to_transformation_matrix()
    points = mesh @ tf[:3, :3].T + tf[:3, 3]
    supports = ideal_support_set(body, points)
    axis = righting_axis(body)
    force = rigid.mass * (shelf_from_world[:3, :3] @ np.asarray(env.scene.px.get_config().gravity))
    opposing = gravity_against_righting(center, force, supports, axis)
    limit = 1.5
    right = witness.get("r_gripper_finger_link")
    if right is None:
        return dict(status="right_pad_geometry_missing", offline_truth_only=True)
    contact = np.array(right["point_shelf_m"])
    inward = np.array(right["inward_shelf"])
    lever = np.cross(contact - supports, inward) @ axis
    any_direction = np.linalg.norm(np.cross(axis, contact - supports), axis=1)
    worst = int(np.argmax(opposing))
    bands = scan_contact_moment_bands(held, model, supports[worst], axis, opposing[worst], limit)
    result = dict(status="static_righting_moment_audited", offline_truth_only=True,
                mass_kg=float(rigid.mass), righting_axis_shelf=axis.tolist(), center_of_mass_shelf_m=center.tolist(),
                support_points_shelf_m=supports.tolist(), gravity_resisting_nm=opposing.tolist(),
                right_pad_force_limit_n=limit, right_pad_normal_moment_upper_nm=(limit * lever).tolist(),
                right_pad_any_direction_upper_nm=(limit * any_direction).tolist(),
                favorable_normal_min_force_n=[float(t / r) if r > 1e-6 else None for t, r in zip(opposing, lever)],
                optimistic_opposing_pad_scan=bands)
    if analysis == "pivot-clock":
        cell = checker.shelf_arm_frames.cell
        limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
        result["axial_support_relocation"] = scan_axial_support(checker, body, points, center, force, limits, held)
    elif analysis == "asymmetric":
        gap, gap_reason = None, None
        try:
            gap = minimum_gripper_gap(checker)
        except Rejected as exc:
            gap_reason = str(exc)
        staggered = scan_staggered_bands(held, model, supports[worst], axis, opposing[worst], limit, minimum_gap=gap)
        result["staggered_pad_scan"] = staggered
        if gap is not None:
            reachable_aperture = [c for c in staggered["optimistic_feasible"] if c["aperture_m"] >= gap]
            staggered["minimum_projected_gap_m"] = gap
            staggered["passed_minimum_gap"] = len(reachable_aperture)
            staggered["best_above_minimum_gap"] = reachable_aperture[:8]
        elif gap_reason:
            staggered["minimum_gap_reason"] = gap_reason
    return result


def pad_moment_geometry(checker, model, held, surface, q, tip, shelf_from_plan, request, *, required=None):
    rows = []
    pads, penetration = pad_and_arm_contacts(checker, held, q, tip, request, evidence=rows)
    required = set(FINGERS) if required is None else set(required)
    if not required.issubset(pads):
        raise Rejected("righting preload could lose a required inner-pad contact")
    if required != set(FINGERS) and any(r["finger"] not in pads for r in rows):
        raise Rejected("one-pad guide can move contact onto an unqualified finger surface")
    palm = shelf_from_plan @ tip
    axis = righting_axis(held)
    supports = ideal_support_set(held, surface)
    geometry = {}
    for side in sorted(pads):
        candidates = [r for r in rows if r["in_pad_axial_band"] and r["finger"] == side]
        deepest = max(candidates, key=lambda r: r["depth_m"])
        point = palm[:3, :3] @ deepest["palm_xyz_m"] + palm[:3, 3]
        inward = radial_contact_load(point, held, model)
        lever = righting_lever(point, inward, supports, axis)
        depth = deepest["depth_m"]
        geometry[side] = dict(point_shelf_m=point.tolist(), inward_shelf=inward.tolist(),
                              min_righting_lever_m=lever, depth_m=depth, lever_depth_m2=lever * depth)
    return geometry, penetration, sum(v["lever_depth_m2"] for v in geometry.values())


def nominal_torque_witness(checker, model, held):
    from mplib.collision_detection.fcl import CollisionRequest

    q = checker.start
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(q)
    tip = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    witness, _, _ = pad_moment_geometry(checker, model, held, model.support_points(144), q, tip,
                                         np.linalg.inv(checker.scene.plan_from_slot),
                                         CollisionRequest(num_max_contacts=32, enable_contact=True))
    return dict(status="nominal_contact_moment_checked", nominal_pad_geometry=witness, arm_commands=0)


def screen_one_pad_guide(checker, model, held, limits, dt, *, check_commands, rock=False):
    """Release the adverse pad while the shelf still carries the bottle."""
    from mplib.collision_detection.fcl import CollisionRequest

    start = checker.start.copy()
    idx, jaws = checker.indices, checker.jaws
    pp = checker.pp
    fk = pp.pinocchio_model
    frame = checker.scene.plan_from_slot
    shelf_from_plan = np.linalg.inv(frame)
    surface = model.support_points(144)
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    result = dict(status="one_pad_guide_not_admitted", mode="guide-rock" if rock else "guide", arm_commands=0, trials=[])

    def palm(q):
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(pp.move_group_link_id).to_transformation_matrix()

    right, left = "r_gripper_finger_link", "l_gripper_finger_link"
    nominal_tip = palm(start)
    reference, _, _ = pad_moment_geometry(checker, model, held, surface, start, nominal_tip, shelf_from_plan, request)
    result["nominal_pad_geometry"] = reference
    if reference[right]["min_righting_lever_m"] < .01 or reference[left]["min_righting_lever_m"] >= 0.:
        raise Rejected("the held bottle does not offer a beneficial right and adverse left pad")
    link = list(fk.get_link_names()).index(right)
    palm(start)
    original_right = fk.get_link_pose(link).to_transformation_matrix()[:3, 3].copy()
    drive = np.asarray(reference[right]["inward_shelf"])
    family = []
    for x in (0., -.001, .001):
        pose = held.copy()
        pose[0, 3] += x
        family.append((x, pose))

    for opening, inward in product((.00030, .00050, .00070), (0., .00008, .00015)):
        row = dict(opening_each_m=opening, inward_bias_m=inward, checked_samples=0, stages=[])
        result["trials"].append(row)
        try:
            endpoint = start.copy()
            endpoint[jaws] += opening
            palm(endpoint)
            moved = fk.get_link_pose(link).to_transformation_matrix()[:3, 3]
            cancel = original_right - moved + inward * (frame[:3, :3] @ drive)
            endpoint[idx] += solve_palm_translation(checker, cancel, joint_step_max=.005)
            checker.start = endpoint
            pushed = endpoint.copy()
            push = .00016 * (frame[:3, :3] @ drive)
            angle = None
            if rock:
                anchor = frame[:3, :3] @ reference[right]["point_shelf_m"] + frame[:3, 3]
                angle = frame[:3, :3] @ righting_axis(held) * np.deg2rad(.12)
                offset = palm(endpoint)[:3, 3] - anchor
                push += Rotation.from_rotvec(angle).apply(offset) - offset
            pushed[idx] += solve_palm_translation(checker, push, joint_step_max=.004, delta_rotation=angle)
            checker.start = start
            qlimits = np.asarray(pp.joint_limits)[idx]
            for label, a, b in (("unload_left", start, endpoint), ("guide_right", endpoint, pushed)):
                route = np.stack((a[idx], b[idx]))
                if np.any(route < qlimits[:, 0]) or np.any(route > qlimits[:, 1]):
                    raise Rejected("one-pad route exceeds joint travel")
                geometry = dict(phase=label, arm_path_rad=route.tolist(), jaws_endpoint_m=b[jaws].tolist())
                row["stages"].append(geometry)
                check_commands(checker, geometry, dt)
                for k, progress in enumerate(np.linspace(0., 1., 33)):
                    t = progress**3 * (10. + progress * (-15. + 6. * progress))
                    q = a + t * (b - a)
                    tip = palm(q)
                    for x, pose in family:
                        for follow in ((0.,) if label == "unload_left" else (0., .5, 1.)):
                            response = supported_response(pose, surface, np.deg2rad(.12) * follow * t)
                            row["last_check"] = dict(phase=label, sample=k, lateral_m=x, object_follow=follow)
                            check_support_envelope(response, surface, limits)
                            if slot_geometry(checker, response):
                                faces = blocked_contacts(checker.scene, response, sample_limit=None)
                                if not faces:
                                    raise Rejected("one-pad shelf support face cannot be resolved")
                                verify_deck_faces(faces, limits[0])
                            witnesses, peak, _ = pad_moment_geometry(checker, model, response, surface, q, tip,
                                                                     shelf_from_plan, request, required=(right,))
                            row["last_check"]["observed_pads"] = sorted(witnesses)
                            if peak > .00065 or witnesses[right]["min_righting_lever_m"] < .01:
                                raise Rejected("one-pad load lost its small-contact or positive-lever bound")
                            if (label == "guide_right" or progress == 1.) and left in witnesses:
                                raise Rejected("opposing pad did not unload across the complete pose family")
                            row["checked_samples"] += 1
            row["status"] = "geometry_checked"
            result["status"] = "one_pad_guide_geometry_candidate"
        except Rejected as exc:
            row.update(status="geometry_rejected", reason=str(exc))
        finally:
            checker.start = start
            checker.place(held, start)
    return result


def torque_proposals(mode, palm, held, witness):
    favorable, adverse = sorted(witness.values(), key=lambda r: r["min_righting_lever_m"], reverse=True)
    if favorable["min_righting_lever_m"] < .005:
        raise Rejected("neither measured pad has a positive righting lever")
    if mode == "load":
        direction = np.asarray(favorable["inward_shelf"])
        for shift in (.00010, .00020, .00030):
            yield dict(translation_m=shift * direction, rotation_rad=np.zeros(3), magnitude=shift)
    else:
        anchor = np.asarray(adverse["point_shelf_m"])
        axis = righting_axis(held)
        for angle, pulse in product((.12, .24), (0., .00010)):
            twist = axis * np.deg2rad(angle)
            offset = palm[:3, 3] - anchor
            delta = Rotation.from_rotvec(twist).apply(offset) - offset + pulse * np.asarray(favorable["inward_shelf"])
            yield dict(translation_m=delta, rotation_rad=twist, magnitude=angle, normal_addition_m=pulse)


def screen_contact_torque(checker, model, held, limits, dt, *, mode, check_commands):
    from mplib.collision_detection.fcl import CollisionRequest

    start = checker.start.copy()
    idx = checker.indices
    pp = checker.pp
    frame = checker.scene.plan_from_slot
    shelf_from_plan = np.linalg.inv(frame)
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    surface = model.support_points(144)
    outcome = dict(status="contact_torque_not_admitted", mode=mode, arm_commands=0, trials=[])

    def palm(q):
        pp.pinocchio_model.compute_forward_kinematics(q)
        return pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()

    start_tip = palm(start)
    profiles, nominal = {}, None
    for x in (0., -.001, .001):
        pose = held.copy()
        pose[0, 3] += x
        witness, _, score = pad_moment_geometry(checker, model, pose, surface, start, start_tip, shelf_from_plan, request)
        profiles[x] = (pose, score)
        if x == 0.:
            nominal = witness
    outcome["nominal_pad_geometry"] = nominal
    for candidate in torque_proposals(mode, shelf_from_plan @ start_tip, held, nominal):
        row = {name: value.tolist() if isinstance(value, np.ndarray) else value for name, value in candidate.items()}
        row.update(checked_samples=0, terminal_improvements=[])
        outcome["trials"].append(row)
        try:
            delta = candidate["translation_m"]
            if np.linalg.norm(delta) > .00080:
                raise Rejected("righting preload exceeds the 0.8 mm arm motion bound")
            goal = start[idx] + solve_palm_translation(checker, frame[:3, :3] @ delta, joint_step_max=.005,
                                                        delta_rotation=frame[:3, :3] @ candidate["rotation_rad"])
            geometry = row["arm_geometry"] = dict(arm_path_rad=np.stack((start[idx], goal)).tolist())
            bounds = np.asarray(pp.joint_limits)[idx]
            if np.any(goal < bounds[:, 0]) or np.any(goal > bounds[:, 1]):
                raise Rejected("righting preload exceeds arm joint travel")
            check_commands(checker, geometry, dt)
            commands = np.vstack((start[idx], supported_roll_commands(np.array(geometry["arm_path_rad"]))))
            mids = .5 * (commands[1:] + commands[:-1])
            probes = np.vstack((commands[:1], np.stack((mids, commands[1:]), axis=1).reshape(-1, 7)))
            for i, arm in enumerate(probes):
                q = start.copy()
                q[idx] = arm
                tip = palm(q)
                for x, (pose, baseline) in profiles.items():
                    for fraction in (0., .5, 1.):
                        response = supported_response(pose, surface, np.deg2rad(.20) * fraction * i / (len(probes) - 1))
                        row["last_check"] = dict(sample=i, lateral_m=x, object_follow=fraction)
                        check_support_envelope(response, surface, limits)
                        if slot_geometry(checker, response):
                            faces = blocked_contacts(checker.scene, response, sample_limit=None)
                            if not faces:
                                raise Rejected("righting support face cannot be resolved")
                            verify_deck_faces(faces, limits[0])
                        measured, peak, score = pad_moment_geometry(checker, model, response, surface, q, tip,
                                                                  shelf_from_plan, request)
                        row["peak_pad_depth_m"] = max(row.get("peak_pad_depth_m", 0.), peak)
                        row["checked_samples"] += 1
                        if i == len(probes) - 1:
                            row["terminal_improvements"].append(dict(lateral_m=x, object_follow=fraction,
                                                                     proxy_change_m2=score - baseline, pads=measured))
            if min(v["proxy_change_m2"] for v in row["terminal_improvements"]) <= 1e-7:
                raise Rejected("signed righting leverage does not improve across the complete response family")
            row["status"] = "geometry_checked"
            outcome["status"] = "contact_torque_geometry_candidate"
        except Rejected as exc:
            row.update(status="geometry_rejected", reason=str(exc))
        finally:
            checker.place(held, start)
    return outcome
