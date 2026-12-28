"""Test a millimetre-scale open-jaw unloading move in the full shelf simulator."""

import argparse
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dataset_station import ARM, as_array, capture
from full_shelf_active_view import audit_start, entity_names, stock_contact_gate
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import detect, run, sensor_views
from pregrasp_check import load_planner
from recovery import Rejected
from recovery_acceptance import supported_departure_evidence


def planner_contacts(world):
    from mplib.collision_detection.fcl import CollisionRequest

    active = {}
    for hit in world.check_collision(CollisionRequest(num_max_contacts=16, enable_contact=True)):
        depths = [float(point.penetration_depth) for point in hit.res.get_contacts()]
        if not depths or not np.isfinite(depths).all() or min(depths) < 0.:
            raise Rejected("indeterminate swept collision")
        pair = tuple(sorted((hit.link_name1, hit.link_name2)))
        active[pair] = max(active.get(pair, 0.), max(depths))
    return active


def sweep_departure(initial, samples, allowed, *, depth_slack=1e-5):
    """Allow only diminishing initial contact; never new or renewed contact."""
    if set(initial) - {allowed} or initial.get(allowed, 0.) > .0006:
        return False, "initial collision is not the shallow target-gripper contact"
    minimum = initial.get(allowed, 0.)
    released = allowed not in initial
    for contacts in samples:
        if set(contacts) - {allowed}:
            return False, "new collision pair"
        if allowed not in contacts:
            released = True
            continue
        if released:
            return False, "renewed collision"
        if contacts[allowed] > minimum + depth_slack:
            return False, "initial contact deepens"
        minimum = min(minimum, contacts[allowed])
    return (True, None) if released else (False, "terminal contact remains")


def plan_departure(env, shelf, target, seeds, frozen, spans=(.002, .004, .006), *, frontward=False,
                   front_normal_only=False, axis_fit=None):
    from dsynth.planning.utils import get_fcl_object_name

    solver = load_planner(env, frozen)
    planner = solver.planner
    world = planner.planning_world
    indices = np.asarray(planner.move_group_joint_indices, dtype=int)
    robot = env.agent.robot
    q = as_array(robot.get_qpos()).reshape(-1)[4:].astype(float)
    start = q[indices].copy()
    expected = [joint.name for joint in robot.get_active_joints()][4:]
    if tuple(expected[i] for i in indices) != ARM:
        raise Rejected("unexpected arm ordering in the collision model")
    links = {j.name: j for j in robot.get_active_joints()}
    limits = np.stack([as_array(links[name].get_limits())[0] for name in ARM])
    to_shelf = np.linalg.solve(matrix(shelf), solver.world_from_plan.to_transformation_matrix())
    allowed = tuple(sorted(("gripper_link", get_fcl_object_name(target))))
    world.set_qpos_all(start)
    initial = planner_contacts(world)

    def palm(arm):
        full = q.copy()
        full[indices] = arm
        planner.pinocchio_model.compute_forward_kinematics(full)
        return to_shelf @ planner.pinocchio_model.get_link_pose(
            planner.move_group_link_id).to_transformation_matrix()

    start_pose = palm(start)
    step = .0001
    jac = np.empty((6, 7))
    for i, unit in enumerate(np.eye(7)):
        frame = palm(start + step * unit)
        jac[:3, i] = (frame[:3, 3] - start_pose[:3, 3]) / step
        jac[3:, i] = Rotation.from_matrix(frame[:3, :3] @ start_pose[:3, :3].T).as_rotvec() / step
    weight = np.array([1., 1., 1., .12, .12, .12])
    away = start_pose[:3, 3] - np.median(seeds, axis=0)
    away /= max(np.linalg.norm(away), .001)
    directions = np.array([d for d in product((-1., 0., 1.), repeat=3) if any(d)])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    if axis_fit is not None:
        directions = [bottle_axis_departure(start_pose[:3, 3], axis_fit)]
    elif front_normal_only:
        directions = [np.array([0., -1., 0.])]
    elif frontward:
        directions = sorted((d for d in directions if d[1] < -.65 and abs(d[2]) < .35),
                            key=lambda d: (d[1], -float(d @ away)))
    else:
        directions = sorted(directions, key=lambda d: float(d @ away), reverse=True)
    receipt = dict(start_contacts=[dict(pair=pair, depth_m=depth) for pair, depth in initial.items()],
                   start_palm_shelf_m=start_pose[:3, 3].tolist(), attempts=[],
                   direction_constraint=("observed_bottle_axis_radial" if axis_fit is not None else
                                         "front_normal" if front_normal_only else
                                         ("front_horizontal" if frontward else "away_preferred")),
                   status="no_checked_departure")
    try:
        for span in spans:
            for direction in directions:
                delta, *_ = np.linalg.lstsq(jac * weight[:, None], np.r_[span * direction, 0., 0., 0.] * weight,
                                            rcond=1e-4)
                if (np.max(np.abs(delta)) > .045 or np.any(start + delta < limits[:, 0])
                        or np.any(start + delta > limits[:, 1])):
                    continue
                end = palm(start + delta)
                traveled = end[:3, 3] - start_pose[:3, 3]
                attitude = float(Rotation.from_matrix(end[:3, :3] @ start_pose[:3, :3].T).magnitude())
                if (np.linalg.norm(traveled - span * direction) > .0006
                        or attitude > np.deg2rad(.5)):
                    continue
                checked = []
                for sample in np.linspace(start, start + delta, 41)[1:]:
                    world.set_qpos_all(sample)
                    checked.append(planner_contacts(world))
                ok, reason = sweep_departure(initial, checked, allowed)
                row = dict(displacement_shelf_m=traveled.tolist(), joint_delta_rad=delta.tolist(),
                           palm_rotation_deg=float(np.rad2deg(attitude)), reason=reason)
                receipt["attempts"].append(row)
                if not ok:
                    continue
                progress = np.linspace(0., 1., 25)
                smooth = progress**3 * (10. - 15. * progress + 6. * progress**2)
                path = start + smooth[:, None] * delta
                dt = float(env.control_timestep)
                vmax = float(np.abs(np.diff(path, axis=0)).max() / dt)
                amax = float(np.abs(np.diff(path, n=2, axis=0)).max() / dt**2)
                if vmax > .09 or amax > .25:
                    row["reason"] = "departure exceeds reduced observation dynamics"
                    continue
                receipt.update(status="departure_path_checked", chosen=row, arm_path=path.tolist(),
                               max_joint_speed_rad_s=vmax, max_joint_accel_rad_s2=amax)
                return receipt
    finally:
        world.set_qpos_all(start)
    return receipt


def bottle_axis_departure(palm_shelf, fit):
    palm = np.asarray(palm_shelf, dtype=float)
    origin = np.asarray(fit["origin_m"], dtype=float)
    axis = np.asarray(fit["upright"], dtype=float)
    if (palm.shape != (3,) or origin.shape != (3,) or axis.shape != (3,)
            or not np.isfinite([palm, origin, axis]).all() or not .98 <= np.linalg.norm(axis) <= 1.02):
        raise Rejected("missing reliable visual bottle axis")
    axis = axis / np.linalg.norm(axis)
    delta = palm - origin
    radial = delta - float(delta @ axis) * axis
    length = np.linalg.norm(radial)
    if length <= .01 or radial[1] / length > -.65:
        raise Rejected("observed radial withdrawal does not lead toward the aisle")
    return radial / length


def scene_contacts(env):
    contacts = {}
    for contact in env.scene.get_contacts():
        name = tuple(sorted(getattr(body, "entity", body).name for body in contact.bodies))
        impulse = max((float(np.linalg.norm(p.impulse)) for p in contact.points), default=0.)
        if impulse > 1e-5:
            contacts[name] = max(impulse, contacts.get(name, 0.))
    return contacts


def axis_and_twist(reference, current, vertical):
    tilt = float(np.rad2deg(np.arccos(np.clip(vertical @ current[:, 2], -1., 1.))))
    relative = Rotation.from_matrix(reference.T @ current).as_quat()
    twist = float(np.rad2deg(2. * np.arctan2(abs(relative[2]), abs(relative[3]))))
    return tilt, twist


def execute_departure(hold, shelf, target, path, *, upright_motion=False, require_deck=False, watch_deck=False):
    env = hold.env
    products = env.actors["products"]
    robot = {name for link in hold.robot.get_links() for name in entity_names(link)}
    target_names = entity_names(target)
    stock = {name for actor in products.values() for name in entity_names(actor)}
    deck = entity_names(shelf)
    obstacles = stock | deck
    anchors = {name: matrix(actor)[:3, 3] for name, actor in products.items() if actor is not target}
    begin = matrix(target)
    palm = next(link for link in hold.robot.get_links() if link.name == "gripper_link")
    palm_start = matrix(palm)
    shelf_basis = matrix(shelf)[:3, :3]
    allowed = {tuple(sorted((name, "gripper_link"))) for name in target_names}
    original = scene_contacts(env)
    initial = max((value for pair, value in original.items() if pair in allowed), default=0.)
    check_deck = upright_motion or require_deck
    monitor_deck = check_deck or watch_deck

    def on_deck(contacts):
        return any(set(pair) & deck and set(pair) & target_names for pair in contacts)

    outcome = dict(status="guarded_stop", arm_commands=0, initial_impulse_ns=initial, samples=[],
                   release_mode="open_hand_palm_support", independent_standing=False,
                   initial_deck_contact=on_deck(original), release_confirmation="departure_incomplete")
    if not np.isfinite(initial) or initial <= 0. or len(allowed.intersection(original)) != 1:
        return dict(outcome, detail="single physical gripper contact not confirmed",
                    release_confirmation="palm_support_not_established")
    if monitor_deck and not outcome["initial_deck_contact"]:
        return dict(outcome, detail="cannot unload onto an unverified physical support",
                    release_confirmation="deck_support_not_established")
    previous = env._after_simulation_step
    clean_substeps = 0
    substeps_per_sample = int(round(float(env.control_timestep) / float(env.scene.timestep)))
    peak = 0.
    over = 0
    supported_substeps = 0
    unsupported_substeps = 0
    upright_limit = None
    standing_frames = []
    if upright_motion:
        initial_tilt, _ = axis_and_twist(begin[:3, :3], begin[:3, :3], shelf_basis[:, 2])
        if initial_tilt > 1.8:
            return dict(outcome, detail="near-upright unload requires at most 1.8 degrees of initial tilt")
        upright_limit = min(3., initial_tilt + 1.)
        outcome.update(initial_tilt_deg=initial_tilt, tilt_limit_deg=upright_limit,
                       peak_tilt_deg=initial_tilt, peak_twist_deg=0., independent_standing=False)

    def monitor():
        nonlocal clean_substeps, peak, over, supported_substeps, unsupported_substeps
        previous()
        active = scene_contacts(env)
        for pair, impulse in active.items():
            names = set(pair)
            if pair in allowed:
                continue
            if names & robot and names & obstacles:
                raise Rejected(f"new robot-obstacle contact: {pair}")
            if names & target_names and names & (stock - target_names):
                if pair not in original or (monitor_deck and impulse > original[pair] + .004):
                    raise Rejected(f"new or increased target-neighbor contact: {pair}")
        contact = max((v for pair, v in active.items() if pair in allowed), default=0.)
        peak = max(peak, contact)
        if contact > initial + max(.002, .20 * initial):
            over += 1
            if over >= 2:
                raise Rejected("existing gripper contact pressure increased for two physics substeps")
        else:
            over = 0
        if contact > 0.:
            if clean_substeps >= substeps_per_sample:
                raise Rejected("gripper touched the target again after separating")
            clean_substeps = 0
        else:
            clean_substeps += 1
        actual = matrix(target)
        drift = float(np.linalg.norm(actual[:3, 3] - begin[:3, 3]))
        rotation = float(Rotation.from_matrix(actual[:3, :3] @ begin[:3, :3].T).magnitude())
        if monitor_deck:
            if on_deck(active):
                supported_substeps += 1
                unsupported_substeps = 0
            else:
                supported_substeps = 0
                unsupported_substeps += 1
                if unsupported_substeps > 4:
                    outcome["release_confirmation"] = "lost_deck_support_during_departure"
                    raise Rejected("bottle lost continuous deck support while unloading")
        if upright_motion:
            tilt, twist = axis_and_twist(begin[:3, :3], actual[:3, :3], shelf_basis[:, 2])
            outcome["peak_tilt_deg"] = max(outcome["peak_tilt_deg"], tilt)
            outcome["peak_twist_deg"] = max(outcome["peak_twist_deg"], twist)
            if drift > .004 or tilt > upright_limit or twist > 3.:
                raise Rejected(f"upright unload limit: translation={drift:.4f} m, "
                               f"tilt={tilt:.2f} deg, axial twist={twist:.2f} deg")
        elif drift > .004 or rotation > np.deg2rad(1.):
            outcome["release_confirmation"] = "target_motion_exceeded_departure_limit"
            raise Rejected(f"bottle moves with the separating tool ({drift:.4f} m, "
                           f"{np.rad2deg(rotation):.2f} deg)")

    env._after_simulation_step = monitor
    try:
        for arm in np.vstack((path, np.repeat(path[-1:], 20, axis=0))):
            outcome["arm_commands"] += 1
            hold.step(arm)
            drift = max(float(np.linalg.norm(matrix(products[name])[:3, 3] - initial_p))
                        for name, initial_p in anchors.items())
            if drift > .0015:
                raise Rejected("neighbor moved during separation")
            outcome["samples"].append(dict(neighbor_max_m=drift, consecutive_clear_substeps=clean_substeps))
            if check_deck:
                standing_frames.append(matrix(target))
        settle = None
        if check_deck:
            window = np.asarray(standing_frames[-20:])
            slide = float(np.linalg.norm(window[:, :3, 3] - window[-1, :3, 3], axis=1).max())
            spin = Rotation.from_matrix(window[-1, :3, :3].T @ window[:, :3, :3]).magnitude()
            angle = float(np.rad2deg(spin.max()))
            tilt = float(np.rad2deg(np.arccos(np.clip(window[:, :3, 2] @ shelf_basis[:, 2], -1., 1.))).max())
            outcome.update(settle_translation_m=slide, settle_rotation_deg=angle,
                           settle_peak_tilt_deg=tilt, consecutive_deck_substeps=supported_substeps)
            settle = (slide, angle, tilt)
        confirmation = supported_departure_evidence(
            initial_contact_ns=initial, still_touching=bool(allowed.intersection(scene_contacts(env))),
            clean_substeps=clean_substeps, required_substeps=substeps_per_sample * 20,
            deck_substeps=supported_substeps if check_deck else None, settle=settle)
        outcome["release_confirmation"] = confirmation
        if confirmation not in ("independent_deck_standing_verified", "separated_standing_not_checked"):
            raise Rejected(confirmation)
        if watch_deck and supported_substeps < substeps_per_sample * 20:
            outcome["release_confirmation"] = "deck_support_not_sustained"
            raise Rejected("physical deck contact not sustained through separation")
        if confirmation == "independent_deck_standing_verified":
            outcome.update(independent_standing=True, independent_deck_support=True)
        outcome["status"] = "contact_released_and_stock_stable"
    except (RuntimeError, Rejected) as exc:
        outcome["detail"] = str(exc)
    finally:
        env._after_simulation_step = previous
        outcome["station"] = hold.report()
        outcome["peak_gripper_impulse_ns"] = peak
        actual = matrix(target)
        palm_motion = shelf_basis.T @ (matrix(palm)[:3, 3] - palm_start[:3, 3])
        outcome["actual_gripper_displacement_shelf_m"] = palm_motion.tolist()
        outcome["latest_clear_substeps"] = clean_substeps
        if monitor_deck:
            outcome["consecutive_deck_substeps"] = supported_substeps
        outcome["still_touching"] = bool(allowed.intersection(scene_contacts(env)))
        outcome["target_translation_m"] = float(np.linalg.norm(actual[:3, 3] - begin[:3, 3]))
        outcome["target_rotation_deg"] = float(np.rad2deg(Rotation.from_matrix(
            actual[:3, :3] @ begin[:3, :3].T).magnitude()))
    return outcome


def try_release(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, execute, span):
    inverse = np.linalg.inv(matrix(shelf))
    change, _, seeds = detect(before, sensor_views(settled, inverse), nominal, search)
    if seeds is None:
        return dict(status="no_observed_target", arm_commands=0, change=change)
    audit = audit_start(hold.env, planner=planner)
    obstacles = entity_names(shelf) | {name for actor in hold.env.actors["products"].values()
                                      for name in entity_names(actor)}
    contacts = stock_contact_gate(audit, obstacles)
    targets = entity_names(target)
    if len(contacts) != 1 or "gripper_link" not in contacts[0]["pair"] or not targets.intersection(contacts[0]["pair"]):
        return dict(status="unhandled_initial_contact", arm_commands=0, physical_stock_contacts=contacts)
    try:
        design = plan_departure(hold.env, shelf, target, seeds, planner, spans=(span,))
    except Rejected as exc:
        return dict(status="no_checked_departure", arm_commands=0, reason=str(exc), physical_stock_contacts=contacts)
    result = dict(status=design["status"], arm_commands=0, physical_stock_contacts=contacts,
                  plan=design["chosen"] if "chosen" in design else None, departure=design)
    if execute and design["status"] == "departure_path_checked":
        evidence = execute_departure(hold, shelf, target, np.array(design["arm_path"]))
        capture(hold.env.get_obs(), out / "after_departure.npz", include_right_head=True)
        result.update(status=evidence["status"], arm_commands=evidence["arm_commands"], execution=evidence)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--calibration", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--planner", required=True, type=Path)
    p.add_argument("--impulse", choices=("tip", "nudge"), default="nudge")
    p.add_argument("--span-mm", type=int, choices=(2, 4, 6), default=2)
    p.add_argument("--published-shelf", type=Path)
    p.add_argument("--aligned-stations", type=Path)
    p.add_argument("--aligned-stations-sha256")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if bool(args.aligned_stations) != bool(args.aligned_stations_sha256):
        p.error("aligned station file and its hash are required together")
    frozen = args.planner.resolve(strict=True)
    run(args.assets.resolve(strict=True), args.calibration.resolve(strict=True), args.out.resolve(),
        "cuda:0", "GenericRedWineBottle", True, args.impulse,
        scan=partial(try_release, planner=frozen, execute=args.execute, span=args.span_mm * .001),
        published_shelf=args.published_shelf,
        aligned_stations=None if args.aligned_stations is None else
        (args.aligned_stations.resolve(strict=True), args.aligned_stations_sha256))
