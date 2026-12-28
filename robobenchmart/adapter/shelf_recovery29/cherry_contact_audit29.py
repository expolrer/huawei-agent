"""Compare contact patches in physics and collision geometry without planning motion."""

import numpy as np
from scipy.spatial.transform import Rotation

from full_shelf_active_view import entity_names
from full_shelf_recovery_probe import matrix


PAD_WINDOW_M = (-.024, .026)


def patch_status(points):
    if not points:
        return "no_contact"
    return ("inner_pad" if any(PAD_WINDOW_M[0] <= p["tip_m"][2] <= PAD_WINDOW_M[1] for p in points)
            else "outside_inner_pad")


def world_point(transform, position):
    return transform[:3, :3] @ position + transform[:3, 3]


def pair_gap(finger, can, tip_from_plan):
    from mplib.collision_detection.fcl import CollisionRequest, DistanceRequest, collide, distance

    hit = collide(finger, can, CollisionRequest(num_max_contacts=32, enable_contact=True))
    if hit.is_collision():
        contacts = [dict(tip_m=world_point(tip_from_plan, np.asarray(p.pos)).tolist(),
                         depth_m=float(p.penetration_depth)) for p in hit.get_contacts()
                    if np.isfinite(p.pos).all() and np.isfinite(p.penetration_depth)]
        return dict(status="overlap", patch_status=patch_status(contacts), contacts=contacts)
    gap = distance(finger, can, DistanceRequest(enable_nearest_points=True))
    if not np.isfinite(gap.min_distance) or not 0. <= gap.min_distance < 1.:
        return dict(status="distance_unavailable")
    # This mplib binding exposes only the first geometry's nearest point.
    point = np.asarray(gap.nearest_points)
    witness = world_point(tip_from_plan, point).tolist() if point.shape == (3,) and np.isfinite(point).all() else None
    return dict(status="separated", gap_m=float(gap.min_distance), nearest_on_finger_tip_m=witness)


def compare_contact_geometry(checker, tip_from_plan, bodies):
    from dsynth.planning.utils import SapienPlanningWorldV2
    from mplib.collision_detection.fcl import CollisionObject, FCLObject

    def copy_at(obj, pose):
        return FCLObject(obj.name, pose, [CollisionObject(s.get_collision_geometry()) for s in obj.shapes],
                         obj.shape_poses)

    def offsets(comp):
        return [dict(kind=type(s).__name__, contact_offset_m=float(s.contact_offset),
                     rest_offset_m=float(s.rest_offset)) for s in comp.collision_shapes]

    actual = {}
    world_to_plan = checker.planner.world_from_plan.inv()
    for name, comp in bodies.items():
        obj = SapienPlanningWorldV2.convert_physx_component(comp)
        if obj is not None:
            actual[name] = copy_at(obj, world_to_plan * obj.pose)
    if "target" not in actual:
        return dict(status="target_contact_shape_unavailable")

    planner_can = checker.world.get_object(checker.label)
    actual_can = actual["target"]
    links = {item.name: item for item in checker.pp.robot.get_fcl_model().get_collision_objects()}
    cases = {}
    for side, name in (("left", "l_gripper_finger_link"), ("right", "r_gripper_finger_link")):
        if side not in actual or name not in links:
            cases[side] = dict(status="finger_shape_unavailable", planner_names=sorted(links))
            continue
        planner_finger, actual_finger = links[name], actual[side]
        co_located_finger = copy_at(actual_finger, planner_finger.pose)
        delta = np.linalg.solve(planner_finger.pose.to_transformation_matrix(),
                                actual_finger.pose.to_transformation_matrix())
        cases[side] = dict(
            physical_shapes=offsets(bodies[side]),
            planner_geometry=[type(s.get_collision_geometry()).__name__ for s in planner_finger.shapes],
            actual_in_planner_link=delta.tolist(),
            planner=pair_gap(planner_finger, planner_can, tip_from_plan),
            physical_finger_same_frame=pair_gap(co_located_finger, planner_can, tip_from_plan),
            physical_finger=pair_gap(actual_finger, planner_can, tip_from_plan),
            physical_can=pair_gap(planner_finger, actual_can, tip_from_plan),
            physical_both=pair_gap(actual_finger, actual_can, tip_from_plan))
    return dict(status="audit_only", target_physical_shapes=offsets(bodies["target"]), sides=cases)


def audit_closed_patches(guard, frame, target, checker, visual_pose, *, planned_jaws_m=None):
    from mplib.collision_detection.fcl import CollisionRequest

    robot = checker.pp
    robot.pinocchio_model.compute_forward_kinematics(checker.start)
    plan_from_tip = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
    tip_from_plan = np.linalg.inv(plan_from_tip)
    world_from_tip = checker.planner.world_from_plan.to_transformation_matrix() @ plan_from_tip
    tip_from_world = np.linalg.inv(world_from_tip)
    world_from_palm = matrix(guard.palm)
    target_names = entity_names(target)
    finger_names = {name: entity_names(link) for name, link in (
        ("left", guard.env.agent.finger1_link), ("right", guard.env.agent.finger2_link))}
    physics = {name: [] for name in finger_names}
    bodies_by_role = {}
    for contact in guard.env.scene.get_contacts():
        bodies = {getattr(body, "entity", body).name: body for body in contact.bodies}
        if not bodies.keys() & target_names:
            continue
        for name, ids in finger_names.items():
            if not bodies.keys() & ids:
                continue
            bodies_by_role[name] = bodies[next(iter(bodies.keys() & ids))]
            bodies_by_role["target"] = bodies[next(iter(bodies.keys() & target_names))]
            for point in contact.points:
                xyz = np.asarray(point.position)
                impulse = float(np.linalg.norm(point.impulse))
                sep = float(point.separation)
                if impulse > 1e-5 and np.isfinite(xyz).all() and np.isfinite(sep):
                    physics[name].append(dict(tip_m=world_point(tip_from_world, xyz).tolist(),
                                              impulse_ns=impulse, manifold_separation_m=sep))

    # The actor transform is a diagnostic counterfactual, never a planning input.
    actor_in_slot = np.linalg.solve(frame, matrix(target))
    visual_with_actor_center = visual_pose.copy()
    visual_with_actor_center[:3, 3] = actor_in_slot[:3, 3]
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    cases = {}
    jaw_variations = []

    def patches(pose, joints):
        checker.place(pose, joints)
        pairs = []
        for collision in checker.world.check_collision(request):
            pair = sorted((collision.link_name1, collision.link_name2))
            points = []
            for p in collision.res.get_contacts():
                position = np.asarray(p.pos)
                depth = float(p.penetration_depth)
                if np.isfinite(position).all() and np.isfinite(depth):
                    points.append(dict(tip_m=world_point(tip_from_plan, position).tolist(), depth_m=depth))
            pairs.append(dict(pair=pair, patch_status=patch_status(points), points=points))
        return pairs

    try:
        for name, pose in (("tracked_visual_fit", visual_pose),
                           ("actor_translation_only_audit", visual_with_actor_center),
                           ("full_actor_pose_audit", actor_in_slot)):
            cases[name] = patches(pose, checker.start)
        # Geometry comparisons in the same measured pose isolate hull and link-frame differences.
        geometry = compare_contact_geometry(checker, tip_from_plan, bodies_by_role)
        if planned_jaws_m is not None:
            measured = checker.start[checker.jaws]
            wanted = np.asarray(planned_jaws_m, dtype=float)
            if wanted.shape != (2,) or not np.isfinite(wanted).all() or np.max(abs(wanted - measured)) > .001:
                raise ValueError("audit requires the sampled, nearby virtual grasp")
            variants = (("measured", measured), ("dry_common_jaws", wanted),
                        ("virtual_0p15mm_tighter", measured - .00015),
                        ("virtual_0p30mm_tighter", measured - .00030))
            for name, jaws in variants:
                joints = checker.start.copy()
                joints[checker.jaws] = jaws
                shifts = []
                for dx in (0., -.001, .001):
                    pose = visual_pose.copy()
                    pose[0, 3] += dx
                    shifts.append(dict(lateral_offset_m=dx, contacts=patches(pose, joints)))
                jaw_variations.append(dict(case=name, virtual_jaws_m=jaws.tolist(), hypotheses=shifts))
    finally:
        checker.place(visual_pose, checker.start)
    return dict(offline_truth_only=True, released_commands=0, measured_jaws_m=checker.start[checker.jaws].tolist(),
                physics_patch_status={name: patch_status(points) for name, points in physics.items()},
                physics=physics, model=cases, jaw_variations_geometry_only=jaw_variations, pad_window_m=list(PAD_WINDOW_M),
                geometry_in_measured_pose=geometry,
                actor_origin_minus_visual_m=(actor_in_slot[:3, 3] - visual_pose[:3, 3]).tolist(),
                actor_axis_error_deg=float(np.rad2deg(np.arccos(np.clip(
                    actor_in_slot[:3, 2] @ visual_pose[:3, 2], -1., 1.)))),
                planner_tip_from_phys_palm=np.linalg.solve(world_from_palm, world_from_tip).tolist(),
                palm_frame_angle_deg=float(np.rad2deg(Rotation.from_matrix(
                    world_from_palm[:3, :3].T @ world_from_tip[:3, :3]).magnitude())))
