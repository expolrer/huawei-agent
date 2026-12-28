"""Acquire another calibrated view of a tipped item without closing the gripper."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from active_view import choose_view
from dataset_station import as_array, capture
from full_shelf_pose_replay import pick_seeded_surface
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import detect, fixed_view_pairs, points_and_pixels, run, sensor_views
from pregrasp_check import load_planner
from radial_pose import DepthView, estimate
from recovery import Rejected


def entity_names(actor):
    return {getattr(body, "entity", body).name for body in actor._objs}


def audit_start(env, *, planner):
    from mplib.collision_detection.fcl import CollisionRequest

    simulator = env.unwrapped
    planning = load_planner(simulator, planner).planner
    physical_q = as_array(simulator.agent.robot.get_qpos()).reshape(-1)[4:].astype(float)
    planning.robot.set_qpos(physical_q, True)
    world = planning.planning_world
    world.set_qpos_all(physical_q[planning.move_group_joint_indices])
    predicted = []
    for collision in world.check_collision(CollisionRequest(num_max_contacts=16, enable_contact=True)):
        depths = [float(point.penetration_depth) for point in collision.res.get_contacts()]
        predicted.append(dict(pair=[collision.link_name1, collision.link_name2], depths_m=depths))
    robot_names = {name for link in simulator.agent.robot.get_links() for name in entity_names(link)}
    contacts = []
    for contact in simulator.scene.get_contacts():
        pair = [getattr(body, "entity", body).name for body in contact.bodies]
        if not robot_names.intersection(pair):
            continue
        points = contact.points
        contacts.append(dict(pair=pair, min_separation_m=min((float(p.separation) for p in points), default=None),
                             max_impulse_ns=max((float(np.linalg.norm(p.impulse)) for p in points), default=0.)))
    return dict(planning_contacts=predicted, physical_robot_contacts=contacts)


def stock_contact_gate(audit, obstacles):
    return [row for row in audit["physical_robot_contacts"]
            if obstacles.intersection(row["pair"]) and row["max_impulse_ns"] > 1e-5]


def guarded_observe(hold, env, shelf, path, *, at_view=None):
    # Contact scoring reads simulator state, but never provides a pose to the policy.
    products = env.actors["products"]
    anchors = {name: matrix(actor) for name, actor in products.items()}
    robot_links = {name for link in hold.robot.get_links() for name in entity_names(link)}
    obstacles = entity_names(shelf) | {name for actor in products.values() for name in entity_names(actor)}
    previous = env._after_simulation_step
    evidence = dict(arm_commands=0, contacts=[], stock_max_motion_m=0.)

    def observe_substep():
        previous()
        for contact in env.scene.get_contacts():
            a, b = (getattr(body, "entity", body).name for body in contact.bodies)
            if (a in robot_links and b in obstacles) or (b in robot_links and a in obstacles):
                impulse = max((float(np.linalg.norm(p.impulse)) for p in contact.points), default=0.)
                if impulse > 1e-5:
                    evidence["contacts"].append(dict(pair=[a, b], max_point_impulse_ns=impulse))
                    raise Rejected("robot contacted stock or shelf during the observation move")

    def execute(commands):
        for arm in commands:
            evidence["arm_commands"] += 1
            hold.step(arm)
            drift, name = max((float(np.linalg.norm(matrix(actor)[:3, 3] - anchors[name][:3, 3])), name)
                              for name, actor in products.items())
            if drift > evidence["stock_max_motion_m"]:
                evidence.update(stock_max_motion_m=drift, worst_stock_actor=name,
                                worst_stock_command=evidence["arm_commands"])
            if drift > .0015:
                raise Rejected("stock moved during the observation move")

    env._after_simulation_step = observe_substep
    try:
        path = np.asarray(path, dtype=float)
        first = hold.joints_now()[4:11]
        if path.ndim != 2 or path.shape[1] != 7 or not np.isfinite(path).all() or not len(path):
            raise Rejected("invalid observation path")
        if np.max(np.abs(path[0] - first)) > .006:
            raise Rejected("observation path no longer starts at the measured arm")
        execute(np.vstack((path, np.repeat(path[-1:], 12, axis=0))))
        if np.max(np.abs(hold.joints_now()[4:11] - path[-1])) > .003:
            raise Rejected("arm did not settle at the observation joint pose")
        obs = env.get_obs()
        if at_view is not None:
            at_view(obs)
        reverse = np.vstack((path[::-1], first, np.repeat(first[None], 12, axis=0)))
        execute(reverse)
        evidence["returned_arm_error_rad"] = float(np.max(np.abs(hold.joints_now()[4:11] - first)))
        if evidence["returned_arm_error_rad"] > .003:
            raise Rejected("observation did not return to the measured starting arm")
        return obs, dict(evidence, status="observation_completed", station=hold.report())
    except (Rejected, RuntimeError) as exc:
        return None, dict(evidence, status="guarded_stop", reason=str(exc), station=hold.report())
    finally:
        env._after_simulation_step = previous


def quiet_stock_before_observation(hold, target):
    stock = hold.env.actors["products"]
    baseline = {name: matrix(actor) for name, actor in stock.items()}
    previous = baseline.copy()
    target_start = matrix(target)
    stable = 0
    windows = []
    for _ in range(12):
        for _ in range(12):
            hold.step()
        positions = {name: matrix(actor) for name, actor in stock.items()}
        peak, actor = max((float(np.linalg.norm(p[:3, 3] - previous[name][:3, 3])), name)
                          for name, p in positions.items())
        total = max(float(np.linalg.norm(p[:3, 3] - baseline[name][:3, 3])) for name, p in positions.items())
        max_turn = max(float(np.rad2deg(Rotation.from_matrix(p[:3, :3] @ previous[name][:3, :3].T).magnitude()))
                       for name, p in positions.items())
        previous = positions
        target_now = matrix(target)
        target_shift = float(np.linalg.norm(target_now[:3, 3] - target_start[:3, 3]))
        target_turn = float(np.rad2deg(Rotation.from_matrix(target_now[:3, :3] @ target_start[:3, :3].T).magnitude()))
        windows.append(dict(window_stock_motion_m=peak, most_moved=actor, cumulative_stock_motion_m=total,
                            window_stock_rotation_deg=max_turn, target_translation_m=target_shift,
                            target_rotation_deg=target_turn))
        if target_shift > .001 or target_turn > .6 or total > .005:
            return dict(status="passive_scene_changed_before_observation", windows=windows)
        stable = stable + 1 if peak < .0002 and max_turn < .15 else 0
        if stable == 3:
            return dict(status="passive_scene_quiet_for_observation", windows=windows)
    return dict(status="passive_scene_not_quiet_for_observation", windows=windows)


def scan(hold, shelf, target, before, settled_obs, nominal, search, model, out, *, planner, shelf_cell_root=None,
         await_quiet=False):
    passive = None
    if await_quiet:
        passive = quiet_stock_before_observation(hold, target)
        if passive["status"] != "passive_scene_quiet_for_observation":
            return dict(status=passive["status"], passive_precondition=passive, arm_commands=0)
        settled_obs = hold.env.get_obs()
    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    settled = sensor_views(settled_obs, inverse)
    change, _, seeds = detect(before, settled, nominal, search)
    if seeds is None:
        return dict(status="no_observed_target", change=change, arm_commands=0, passive_precondition=passive)
    camera = frame @ settled["wrist"][3]
    choices = []
    audit = audit_start(hold.env, planner=planner)
    products = hold.env.actors["products"]
    obstacles = entity_names(shelf) | {name for actor in products.values() for name in entity_names(actor)}
    engaged = stock_contact_gate(audit, obstacles)
    evidence = dict(status="no_checked_observation_path", attempts=choices, arm_commands=0,
                    observation_start_audit=audit, passive_precondition=passive)
    if audit["planning_contacts"] or engaged:
        return dict(evidence, status="observation_start_in_collision", physical_stock_contacts=engaged)
    checker = None
    if shelf_cell_root is not None:
        from shared_exit import SharedExitCheck
        from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf

        checker = SharedExitCheck(hold.env, target, frame, planner)
        checker.shelf_arm_frames = ShelfArmFrames(checker, cell_from_verified_shelf(shelf_cell_root, nominal))
    for side in (-1, 1):
        try:
            choice = choose_view(hold.env, frame, seeds, camera, planner, side)
        except Rejected as exc:
            choices.append(dict(view_side=side, reason=str(exc)))
            break
        choices.append({k: v for k, v in choice.items() if k != "arm_path"})
        if choice["status"] != "view_path_verified":
            continue
        if checker is not None:
            from shelf_arm_frames import require_arm_frames

            try:
                require_arm_frames(checker, hold.joints_now()[4:11], choice["arm_path"], choices[-1])
            except Rejected as exc:
                choices[-1]["arm_frame_rejection"] = str(exc)
                continue
        obs, motion = guarded_observe(hold, hold.env, shelf, choice["arm_path"])
        choices[-1]["motion"] = motion
        evidence["arm_commands"] += motion["arm_commands"]
        if obs is None:
            return dict(evidence, status="guarded_stop", reason=motion["reason"])
        filename = f"active_wrist_{side}.npz"
        capture(obs, out / filename, include_right_head=True)
        views = sensor_views(obs, inverse)
        # Head views use the settled image; the moved wrist enters only as new calibrated 3D data.
        _, fixed, _ = fixed_view_pairs(before, settled)
        views = {**fixed, "wrist": views["wrist"]}
        crop = search.copy()
        crop[0, 2] = nominal[0, 2] + .012
        crop[1, 1] = nominal[1, 1] - .007
        try:
            merged, _, _ = points_and_pixels(views, crop)
            points, surface = pick_seeded_surface(merged, seeds)
            cameras = [DepthView.measured(d, k, np.linalg.inv(t)) for d, _, k, t in views.values()]
            origins = [t[:3, 3] for _, _, _, t in views.values()]
            _, axis, fit = estimate(points, model, origins, views=cameras)
            # Independent simulation audit after the observation-derived fit.
            actual = (inverse @ matrix(target))[:3, 2]
            angle = float(np.rad2deg(np.arccos(np.clip(axis @ actual, -1., 1.))))
            return dict(evidence, status="active_pose_fit", capture=filename, surface=surface,
                        fit=fit, offline_axis_error_deg=angle)
        except Rejected as exc:
            evidence["status"] = "view_captured_pose_unresolved"
            choices[-1].update(capture=filename, fit_rejection=str(exc))
            camera = frame @ sensor_views(hold.env.get_obs(), inverse)["wrist"][3]
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--planner", required=True, type=Path)
    parser.add_argument("--backend", default="cuda:0", choices=("cpu", "cuda:0", "cuda:1"))
    parser.add_argument("--impulse", default="nudge", choices=("nudge", "tip"))
    args = parser.parse_args()
    planner = args.planner.resolve(strict=True)
    run(args.assets.resolve(strict=True), args.calibration.resolve(strict=True), args.out.resolve(),
        args.backend, "GenericRedWineBottle", True, args.impulse,
        scan=partial(scan, planner=planner), audit_start=partial(audit_start, planner=planner))
