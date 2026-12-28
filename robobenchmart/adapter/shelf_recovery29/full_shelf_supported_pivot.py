"""Test an open-hand tilt correction around a visually estimated shelf support."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dataset_station import ARM, as_array, capture
from full_shelf_active_view import audit_start, entity_names, stock_contact_gate
from full_shelf_contact_release import planner_contacts, scene_contacts
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import detect, run, sensor_views
from payload_geometry import PayloadScene
from pregrasp_check import load_planner
from radial_pose import upright_to
from recovery import Rejected


def pivot_from_depth(observed, radius_at_bottom, deck_z, amount_deg, *, min_tilt_deg=8.):
    axis = np.asarray(observed["upright"])
    origin = np.asarray(observed["origin_m"])
    tilt = float(np.arccos(np.clip(axis[2], -1., 1.)))
    if not min_tilt_deg < np.rad2deg(tilt) < 40. or not 0. < amount_deg < np.rad2deg(tilt):
        raise Rejected("supported probe requires a moderately tipped visible object")
    direction = np.r_[axis[:2] / np.linalg.norm(axis[:2]), 0.]
    up = np.array([0., 0., 1.])
    pivot = origin + radius_at_bottom * (np.cos(tilt) * direction - np.sin(tilt) * up)
    if abs(pivot[2] - deck_z) > .015:
        raise Rejected("visual foot does not agree with the calibrated shelf")

    def payload(fraction):
        t = tilt - np.deg2rad(amount_deg) * fraction
        outward = np.cos(t) * direction - np.sin(t) * up
        up_axis = np.cos(t) * up + np.sin(t) * direction
        return pivot - radius_at_bottom * outward, up_axis, outward

    return payload, direction, pivot


def inward_roll_from_depth(origin, axis, foot_radius, angle_deg):
    outward = np.array([0., -1., 0.])
    outward -= axis * (axis @ outward)
    outward /= np.linalg.norm(outward)
    foot = origin + foot_radius * outward

    def payload(fraction):
        rotation = Rotation.from_euler("x", -angle_deg * fraction, degrees=True)
        arm_normal = rotation.apply(outward)
        return foot - foot_radius * arm_normal, rotation.apply(axis), arm_normal

    return payload, outward, foot


def checked_plan(env, shelf, target, fit, model, nominal, frozen, mode="pivot", *, min_tilt_deg=8., deck_step=None):
    import mplib
    from dsynth.planning.utils import get_fcl_object_name
    from mplib.collision_detection.fcl import FCLObject

    s = matrix(shelf)
    fixed = load_planner(env, frozen)
    planner = fixed.planner
    world = planner.planning_world
    indices = np.asarray(planner.move_group_joint_indices)
    robot = env.agent.robot
    joints = list(robot.get_active_joints())
    if tuple(joints[i + 4].name for i in indices) != ARM:
        raise Rejected("wrong joint order in pivot planner")
    limits = np.stack([as_array(joints[i + 4].get_limits())[0] for i in indices])
    full = as_array(robot.get_qpos()).reshape(-1)[4:].astype(float)
    start = full[indices].copy()
    to_shelf = np.linalg.solve(s, fixed.world_from_plan.to_transformation_matrix())
    label = get_fcl_object_name(target)
    model_scene = PayloadScene(world, fixed, s, label)
    stored = world.get_object(label)
    original_object = FCLObject(label, stored.pose, stored.shapes, stored.shape_poses)
    allowed = tuple(sorted(("gripper_link", label)))
    world.set_qpos_all(start)
    initial = planner_contacts(world)
    if set(initial) - {allowed} or initial.get(allowed, 0.) > .001:
        raise Rejected("motion starts with contact outside the known shallow gripper contact")

    def palm(q):
        adjusted = full.copy()
        adjusted[indices] = q
        planner.pinocchio_model.compute_forward_kinematics(adjusted)
        return to_shelf @ planner.pinocchio_model.get_link_pose(
            planner.move_group_link_id).to_transformation_matrix()

    def place(position, axis):
        pose = np.eye(4)
        pose[:3, :3] = upright_to(axis)
        pose[:3, 3] = position
        world_pose = model_scene.plan_from_slot @ pose
        quat = Rotation.from_matrix(world_pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
        world.add_object(FCLObject(label, mplib.Pose(p=world_pose[:3, 3], q=quat),
                                  model_scene.shapes, model_scene.offsets))
        return pose

    arm_from = palm(start)
    jac = np.empty((6, 7))
    resolution = .0001
    for i, v in enumerate(np.eye(7)):
        frame = palm(start + resolution * v)
        jac[:3, i] = (frame[:3, 3] - arm_from[:3, 3]) / resolution
        jac[3:, i] = Rotation.from_matrix(frame[:3, :3] @ arm_from[:3, :3].T).as_rotvec() / resolution
    axis = np.array(fit["upright"])
    origin = np.array(fit["origin_m"])
    h = float((arm_from[:3, 3] - origin) @ axis)
    if not .045 < h < model.z[-1] - .025:
        raise Rejected("measured gripper is not beside the observed bottle body")
    radial = float(np.interp(h, model.z, model.radius))
    foot_r = float(model.radius[0])
    weights = np.array([1., 1., 1., .12, .12, .12])
    attempted = []
    try:
        if mode == "deck_step":
            if deck_step is None or abs(axis[0]) > .04 or axis[2] < np.cos(np.deg2rad(7.)):
                raise Rejected("deck step requires a checked local support path from the measured near-upright bottle")
            radial_direction = arm_from[:3, 3] - origin - h * axis
            if np.linalg.norm(radial_direction) < .01:
                raise Rejected("deck step requires an observed palm beside the bottle")
            radial_direction /= np.linalg.norm(radial_direction)
            initial_pose = deck_step(0.)
            if (not np.allclose(initial_pose[:3, 3], origin, atol=1e-8) or
                    not np.allclose(initial_pose[:3, 2], axis, atol=1e-8)):
                raise Rejected("deck step must start at the live RGB-D pose")
            direction = np.array([0., 1., 0.])
            foot = origin.copy()

            def payload(fraction):
                goal = deck_step(fraction)
                transform = goal[:3, :3] @ initial_pose[:3, :3].T
                return goal[:3, 3], goal[:3, 2], transform @ radial_direction
        elif mode == "slide":
            direction = np.r_[axis[:2] / np.linalg.norm(axis[:2]), 0.]
            outward = direction * axis[2] - np.array([0., 0., np.linalg.norm(axis[:2])])
            foot = origin + foot_r * outward
            original_y = float(np.mean(nominal[:, 1]))
            advance = min(.003, original_y - origin[1])
            if advance < .001:
                raise Rejected("observed foot reached the nominal depth; require a release check")

            def payload(fraction):
                return origin + [0., advance * fraction, 0.], axis, outward
        elif mode == "inward_roll":
            if abs(axis[0]) > .04 or axis[2] < np.cos(np.deg2rad(7.)):
                raise Rejected("inward roll requires the measured near-upright bottle")
            amount = 1.
            payload, direction, foot = inward_roll_from_depth(origin, axis, foot_r, amount)
        else:
            visual_tilt = float(np.rad2deg(np.arccos(np.clip(axis[2], -1., 1.))))
            amount = min(2., visual_tilt - .8)
            payload, direction, foot = pivot_from_depth(fit, foot_r, nominal[0, 2] + .004,
                                                        amount_deg=amount, min_tilt_deg=min_tilt_deg)
        plan0, axis0, outward0 = payload(0.)
        pad0 = plan0 + axis0 * h + outward0 * radial
        initial_product = {row["obstacle"]: row["depth_m"] for row in
                           model_scene.contacts(place(plan0, axis0))}
        if any(depth is None or depth > .004 for depth in initial_product.values()):
            raise Rejected("visual package starts with an indeterminate or deep fixture overlap")
        corrections = (((1., 0.),) if mode == "deck_step" else
                       ((1., 0.), (1., .00045), (1., .0009), (1., .0015),
                        (.8, .0009), (.8, .0015), (.6, .0009)))
        for gain, relief in corrections:
            qs = []
            package_path = []
            details = dict(gain=gain, upward_relief_m=relief, existing_product_contacts=initial_product,
                           mode=mode)
            attempted.append(details)
            for s0 in np.linspace(0., 1., 25):
                u = s0**3 * (10. - 15. * s0 + 6. * s0**2) * gain
                p, a, r = payload(u)
                p = p + [0., 0., relief * u]
                delta = p + h * a + radial * r - pad0
                q = start + np.linalg.lstsq(jac * weights[:, None], np.r_[delta, 0., 0., 0.] * weights,
                                            rcond=1e-4)[0]
                if (np.max(abs(q - start)) > .045 or np.linalg.norm(delta) > .012
                        or np.any(q < limits[:, 0]) or np.any(q > limits[:, 1])):
                    details["reason"] = "joints or translation outside the small-pivot window"
                    break
                virtual_pose = place(p, a)
                touching = model_scene.contacts(virtual_pose)
                if any(hit["obstacle"] not in initial_product or hit["depth_m"] is None
                       or hit["depth_m"] > initial_product[hit["obstacle"]] + .00025 for hit in touching):
                    details.update(reason="predicted target would press into a fixture or neighbor",
                                   first_conflicting_contacts=touching)
                    break
                world.set_qpos_all(q)
                try:
                    pending = planner_contacts(world)
                except Rejected as exc:
                    details["reason"] = str(exc)
                    break
                if set(pending) - {allowed} or pending.get(allowed, 0.) > .0015:
                    details.update(reason="predicted arm collision outside supporting contact",
                                   first_arm_conflicts=[dict(pair=pair, penetration_m=depth)
                                                        for pair, depth in pending.items()])
                    break
                qs.append(q)
                if mode in ("inward_roll", "deck_step"):
                    package_path.append(virtual_pose.tolist())
            if len(qs) == 25:
                qpath = np.asarray(qs)
                dt = float(env.control_timestep)
                if (np.max(abs(np.diff(qpath, axis=0))) / dt > .09
                        or np.max(abs(np.diff(qpath, n=2, axis=0))) / dt**2 > .25):
                    details["reason"] = "slow-pivot dynamics exceeded"
                    continue
                receipt = dict(status="supported_pivot_checked", foot_shelf_m=foot.tolist(),
                            lean_direction_shelf=direction.tolist(), grasp_contact_height_m=h,
                            planned_righting_deg=amount * gain if mode == "pivot" else 0.,
                            planned_inward_slide_m=advance * gain if mode == "slide" else 0., chosen=details,
                            attempts=attempted, arm_path=qpath.tolist())
                if mode == "inward_roll":
                    receipt.update(planned_inward_roll_deg=amount * gain, package_path_shelf=package_path)
                if mode == "deck_step":
                    receipt["package_path_shelf"] = package_path
                return receipt
        return dict(status="supported_pivot_rejected", attempts=attempted, foot_shelf_m=foot.tolist())
    finally:
        world.add_object(original_object)
        world.set_qpos_all(start)


def execute_checked(hold, shelf, target, commands, *, retain_palm_contact=False, retained_pose=None,
                    inward_roll_deg=None, settle_steps=12, trace_palm=False):
    if not 0 <= settle_steps <= 12:
        raise ValueError("guarded support hold must be within the reviewed time window")
    env = hold.env
    s = matrix(shelf)
    names = entity_names(target)
    robot = {name for link in hold.robot.get_links() for name in entity_names(link)}
    goods = env.actors["products"]
    other_stock = {name for actor in goods.values() if actor is not target for name in entity_names(actor)}
    obstacles = names | other_stock | entity_names(shelf)
    standing = matrix(target)
    safety_pose = standing if retained_pose is None else retained_pose
    previous = env._after_simulation_step
    old_contacts = scene_contacts(env)
    neighbors = {name: matrix(actor)[:3, 3] for name, actor in goods.items() if actor is not target}
    intended = {tuple(sorted(("gripper_link", name))) for name in names}
    deck = entity_names(shelf)
    start_angle = float(np.rad2deg(np.arccos(np.clip(s[:3, 2] @ standing[:3, 2], -1., 1.))))
    safety_angle = float(np.rad2deg(np.arccos(np.clip(s[:3, 2] @ safety_pose[:3, 2], -1., 1.))))
    signed = lambda axis: float(np.rad2deg(np.arctan2(axis[1], axis[2])))
    safety_axis = s[:3, :3].T @ safety_pose[:3, 2]
    start_axis = s[:3, :3].T @ standing[:3, 2]
    report = dict(status="guarded_pivot_stop", arm_commands=0, initial_tilt_deg=start_angle, peak_push_impulse_ns=0.,
                  max_neighbor_translation_m=0.)
    unsupported = 0
    unsupported_by_palm = 0
    if trace_palm:
        shelf_from_world = np.linalg.inv(s)
        report["palm_contact_samples"] = []

    def monitor():
        nonlocal unsupported, unsupported_by_palm
        previous()
        active = scene_contacts(env)
        if trace_palm:
            points = []
            for contact in env.scene.get_contacts():
                pair = tuple(sorted(getattr(body, "entity", body).name for body in contact.bodies))
                if pair not in intended:
                    continue
                for point in contact.points:
                    impulse = float(np.linalg.norm(point.impulse))
                    world_point = np.asarray(point.position)
                    if impulse > 1e-5 and np.isfinite(world_point).all():
                        xyz = shelf_from_world[:3, :3] @ world_point + shelf_from_world[:3, 3]
                        points.append(dict(shelf_m=xyz.tolist(), impulse_ns=impulse))
            report["palm_contact_samples"].append(points)
        if retain_palm_contact:
            unsupported_by_palm = 0 if intended.intersection(active) else unsupported_by_palm + 1
            if unsupported_by_palm > 4:
                raise Rejected("bottle lost sustained palm support during contact repositioning")
        if any(set(pair) & names and set(pair) & deck for pair in active):
            unsupported = 0
        else:
            unsupported += 1
            if unsupported > 4:
                raise Rejected("bottle lost sustained physical support from the deck")
        for pair, value in active.items():
            members = set(pair)
            if pair in intended:
                report["peak_push_impulse_ns"] = max(report["peak_push_impulse_ns"], value)
                if value > .045:
                    raise Rejected("existing target contact exceeds the slow-push limit")
            elif members & robot and members & obstacles:
                raise Rejected(f"new robot contact: {pair}")
            elif members & names and members & other_stock:
                if pair not in old_contacts or value > old_contacts[pair] + .004:
                    raise Rejected(f"new or increased target-neighbor contact: {pair}")
        now = matrix(target)
        angle = float(np.rad2deg(np.arccos(np.clip(s[:3, 2] @ now[:3, 2], -1., 1.))))
        pose_outside_limit = angle > safety_angle + .7
        if inward_roll_deg is not None:
            now_axis = s[:3, :3].T @ now[:3, 2]
            advance = signed(now_axis) - signed(start_axis)
            side = float(np.rad2deg(np.arcsin(np.clip(now_axis[0], -1., 1.))
                                    - np.arcsin(np.clip(safety_axis[0], -1., 1.))))
            pose_outside_limit = (angle > 7. or abs(side) > .7 or advance < -.7
                                  or advance > inward_roll_deg + .7 or signed(now_axis) < signed(safety_axis) - .7)
        if pose_outside_limit or np.linalg.norm(now[:3, 3] - safety_pose[:3, 3]) > .006:
            raise Rejected("target tips further or translates outside the pivot guard")

    env._after_simulation_step = monitor
    try:
        gate = getattr(hold, "shelf_arm_frames", None)
        previous_arm = np.asarray(hold.joints_now()[4:11])
        if gate is not None:
            report["shelf_arm_frames"] = gate.audit(previous_arm, commands)
            if report["shelf_arm_frames"]["status"] != "shelf_arm_frames_passed":
                raise Rejected("planned arm frames leave the selected shelf lane")
        for command in np.vstack((commands, np.repeat(commands[-1:], settle_steps, axis=0))):
            report["arm_commands"] += 1
            hold.step(command)
            if gate is not None:
                actual_arm = np.asarray(hold.joints_now()[4:11])
                actual = gate.audit(previous_arm, actual_arm[None, :])
                if actual["status"] != "shelf_arm_frames_passed":
                    report["live_shelf_arm_stop"] = actual
                    raise Rejected("measured arm frames left the selected shelf lane")
                previous_arm = actual_arm
            drift = max(float(np.linalg.norm(matrix(goods[k])[:3, 3] - p)) for k, p in neighbors.items())
            report["max_neighbor_translation_m"] = max(report["max_neighbor_translation_m"], drift)
            if drift > .0015:
                raise Rejected("neighbor moves during supported correction")
        report["status"] = "supported_pivot_executed"
    except (Rejected, RuntimeError) as error:
        report["reason"] = str(error)
    finally:
        env._after_simulation_step = previous
        measured = matrix(target)
        end = float(np.rad2deg(np.arccos(np.clip(s[:3, 2] @ measured[:3, 2], -1., 1.))))
        report.update(final_tilt_deg=end, improvement_deg=start_angle - end,
                      station=hold.report(), still_supported_by_arm=bool(intended.intersection(scene_contacts(env))))
    return report


def test_pivot(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, execute,
               max_corrections=1, align_foot=False, precise_righting=False):
    inverse = np.linalg.inv(matrix(shelf))
    change, _, _ = detect(before, sensor_views(settled, inverse), nominal, search, model)
    products = hold.env.actors["products"]
    obstacles = entity_names(shelf) | {n for obj in products.values() for n in entity_names(obj)}
    anchors = {name: matrix(actor)[:3, 3] for name, actor in products.items() if actor is not target}
    result = dict(status="bounded_correction_finished", arm_commands=0, steps=[], independent_standing=False)
    for index in range(max_corrections):
        row = dict(correction=index+1, observation=change)
        result["steps"].append(row)
        if "catalog_pose" not in change:
            return dict(result, status="no_supported_visual_pose")
        visual_tilt = float(np.rad2deg(np.arccos(np.clip(change["catalog_pose"]["upright"][2], -1., 1.))))
        row["visual_tilt_before_deg"] = visual_tilt
        mode = "slide" if visual_tilt <= 8.5 and align_foot and not precise_righting else "pivot"
        row["mode"] = mode
        if ((precise_righting and visual_tilt <= 1.8)
                or (not precise_righting and visual_tilt <= 8. and not align_foot)):
            return dict(result, status="visual_upright_candidate_requires_supported_release")
        audit = audit_start(hold.env, planner=planner)
        engaged = stock_contact_gate(audit, obstacles)
        if (len(engaged) != 1 or "gripper_link" not in engaged[0]["pair"]
                or not entity_names(target).intersection(engaged[0]["pair"])):
            row["physical_contact"] = engaged
            return dict(result, status="no_single_known_gripper_support")
        try:
            previous_pose = change["catalog_pose"]
            plan = checked_plan(hold.env, shelf, target, previous_pose, model, nominal, planner, mode=mode,
                                min_tilt_deg=1.8 if precise_righting else 8.)
        except Rejected as error:
            row["reason"] = str(error)
            return dict(result, status="supported_pivot_rejected")
        row["plan"] = plan
        if not execute or plan["status"] != "supported_pivot_checked":
            return dict(result, status=plan["status"])
        physics = execute_checked(hold, shelf, target, np.asarray(plan["arm_path"]))
        row["physics"] = physics
        result["arm_commands"] += physics["arm_commands"]
        obs = hold.env.get_obs()
        capture(obs, out / f"after_supported_pivot_{index + 1:02}.npz", include_right_head=True)
        if physics["status"] != "supported_pivot_executed":
            return dict(result, status=physics["status"])
        cumulative = max(float(np.linalg.norm(matrix(products[name])[:3, 3] - p))
                         for name, p in anchors.items())
        row["cumulative_neighbor_drift_m"] = cumulative
        if cumulative > .0015:
            return dict(result, status="cumulative_neighbor_shift_guard")
        if precise_righting:
            from full_shelf_temporal_track import observe_with_prior

            change, _, _ = observe_with_prior(before, sensor_views(obs, inverse), nominal, search,
                                               model, previous_pose)
        else:
            change, _, _ = detect(before, sensor_views(obs, inverse), nominal, search, model)
        row["next_observation"] = change
        if "catalog_pose" not in change:
            return dict(result, status="fresh_pose_not_verified")
        next_tilt = float(np.rad2deg(np.arccos(np.clip(change["catalog_pose"]["upright"][2], -1., 1.))))
        row["visual_tilt_after_deg"] = next_tilt
        if mode == "slide":
            inward = change["catalog_pose"]["origin_m"][1] - previous_pose["origin_m"][1]
            row["visual_inward_advance_m"] = inward
            if inward < .00035:
                return dict(result, status="no_fresh_visual_advance")
        elif next_tilt > visual_tilt - .30:
            return dict(result, status="no_fresh_visual_improvement")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("assets", "calibration", "out", "planner", "published-shelf", "aligned-stations"):
        p.add_argument("--" + field, required=True, type=Path)
    p.add_argument("--aligned-stations-sha256", required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--max-corrections", type=int, choices=range(1, 13), default=1)
    p.add_argument("--align-foot", action="store_true")
    p.add_argument("--precise-righting", action="store_true")
    a = p.parse_args()
    run(a.assets.resolve(strict=True), a.calibration.resolve(strict=True), a.out.resolve(),
        "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(test_pivot, planner=a.planner.resolve(strict=True), execute=a.execute,
                     max_corrections=a.max_corrections, align_foot=a.align_foot,
                     precise_righting=a.precise_righting),
        published_shelf=a.published_shelf,
        aligned_stations=(a.aligned_stations.resolve(strict=True), a.aligned_stations_sha256))
