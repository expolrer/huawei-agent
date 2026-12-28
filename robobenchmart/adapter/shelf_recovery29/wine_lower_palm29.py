"""Test a lower palm contact on the RGB-D-fitted bottle without releasing its support."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dataset_station import capture
from full_shelf_recovery_probe import matrix
from full_shelf_supported_grasp import fixed_payload_support_sweep, palm_hypotheses
from full_shelf_supported_pivot import execute_checked
from full_shelf_supported_wrist import adaptive_support_nodes, rotate_about_point, slow_segments
from full_shelf_temporal_track import observe_with_prior
from full_shelf_visual_probe import detect, run, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf, require_arm_frames
from shared_exit import SharedExitCheck
from wine_initial_support29 import ALIGNMENT_SHA256, physical_palm_contact
from wine_palm_wrench29 import sample_load


def guided_pose(palm, point, axis, outward, model, start_height, drop, follow_normal):
    def radius_at(h):
        return np.interp(h, model.z, model.radius)

    def normal_angle(h):
        return np.arctan2(radius_at(h + .0015) - radius_at(h - .0015), .003)

    new_height = start_height - drop
    anchor = point - drop * axis + (radius_at(new_height) - radius_at(start_height)) * outward
    turn = np.eye(3)
    if follow_normal:
        delta = normal_angle(new_height) - normal_angle(start_height)
        turn = Rotation.from_rotvec(np.clip(delta, -np.deg2rad(8.), np.deg2rad(8.)) *
                                    np.cross(axis, outward)).as_matrix()
    goal = palm.copy()
    goal[:3, 3] = anchor + turn @ (palm[:3, 3] - point)
    goal[:3, :3] = turn @ palm[:3, :3]
    return goal


def rolling_pose(palm, point, axis, outward, angle_deg):
    tangent = np.cross(axis, outward)
    turn = Rotation.from_rotvec(np.deg2rad(angle_deg) * tangent).as_matrix()
    return rotate_about_point(palm, point, turn)


def compound_rolling_pose(palm, point, axis, outward, angles_deg):
    tangent = np.cross(axis, outward)
    tilt, twist = np.deg2rad(angles_deg)
    return rotate_about_point(palm, point, Rotation.from_rotvec(tilt * tangent + twist * outward).as_matrix())


def anchor_drift(checker, palm, point, axis, path):
    local = palm[:3, :3].T @ (point - palm[:3, 3])
    shelf_x = checker.scene.plan_from_slot[:3, 0]
    fk = checker.pp.pinocchio_model
    q = checker.start.copy()
    drift = []
    for arm in path:
        q[checker.indices] = arm
        fk.compute_forward_kinematics(q)
        reached = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
        delta = reached[:3, :3] @ local + reached[:3, 3] - point
        drift.append([delta @ axis, delta @ shelf_x])
    return np.max(np.abs(drift), axis=0)


def palm_points(checker, pose, joint, pair):
    from mplib.collision_detection.fcl import CollisionRequest

    checker.place(pose, joint)
    for hit in checker.world.check_collision(CollisionRequest(num_max_contacts=32, enable_contact=True)):
        if tuple(sorted((hit.link_name1, hit.link_name2))) == pair:
            yield from (np.asarray(p.pos, dtype=float) for p in hit.res.get_contacts()
                        if np.isfinite(p.pos).all() and p.penetration_depth > 0.)


def witnessed_height_range(checker, pose, joint, pair):
    points = np.asarray(list(palm_points(checker, pose, joint, pair)))
    if not len(points) or np.max(np.ptp(points, axis=0)) > .025:
        raise Rejected("palm contact does not identify one compact load patch")
    package = checker.scene.plan_from_slot @ pose
    heights = (points - package[:3, 3]) @ package[:3, 2]
    return np.array([float(heights.min()), float(heights.max())])


def min_patch_lowering(initial, terminal):
    return float(initial[0] - terminal[1])


def plan_lower(checker, pose, model, dt, progress, *, rolling=False, mixed_axis=False):
    pair, variants = palm_hypotheses(checker, pose)
    seed = checker.start.copy()
    mask = np.ones(len(seed), dtype=bool)
    mask[checker.indices] = False
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(seed)
    palm = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    package = checker.scene.plan_from_slot @ pose
    axis = package[:3, 2]
    points = list(palm_points(checker, pose, seed, pair))
    if not points:
        raise Rejected("no reliable measured palm contact point")
    point = np.median(points, axis=0)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise Rejected("no reliable measured palm contact point")
    height = float((point - package[:3, 3]) @ axis)
    outward = point - package[:3, 3] - height * axis
    if np.linalg.norm(outward) < .008 or not .25 <= height < model.z[-1]:
        raise Rejected("initial contact is outside the reviewed upper bottle band")
    outward /= np.linalg.norm(outward)
    initial = [witnessed_height_range(checker, variant, seed, pair) for variant, _ in variants]
    records = []

    if mixed_axis:
        motions = [(0., False, tilt, twist) for tilt in (-6., 6., -9., 9.) for twist in (-6., 6.)]
    elif rolling:
        motions = [(0., False, angle, 0.) for angle in (-4., 4., -8., 8., -12., 12.)]
    else:
        motions = [(drop, follow, 0., 0.) for drop, follow in
                   ((.008, False), (.008, True), (.012, True), (.012, False), (.016, True))]
    for drop, follow, angle, twist in motions:
        row = dict(target_axial_drop_m=drop, follow_catalog_normal=follow, rolling_angle_deg=angle,
                   radial_twist_deg=twist)
        records.append(row)

        def guide(u):
            if mixed_axis:
                return compound_rolling_pose(palm, point, axis, outward, (angle * u, twist * u))
            if rolling:
                return rolling_pose(palm, point, axis, outward, angle * u)
            return guided_pose(palm, point, axis, outward, model, height, u * drop, follow)

        try:
            samples = round(np.hypot(angle, twist) / 2.) if rolling else round(drop / .002)
            nodes, row["keyframes"] = adaptive_support_nodes(
                checker, pose, seed, mask, guide, outward, pair,
                fractions=np.linspace(0., 1., samples + 1)[1:], max_outward_m=.004,
                max_branch_bisections=1, refine_contact_depths=True)
            if not nodes or row["keyframes"][-1]["fraction"] != 1. or "inset_m" not in row["keyframes"][-1]:
                raise Rejected("no continuous shallow-contact path to the lower band")
            path = slow_segments(seed[checker.indices], nodes, dt)
            if len(path) > 180:
                raise Rejected("lower-band path exceeds the slow support command budget")
            if rolling:
                axial, lateral = anchor_drift(checker, palm, point, axis, path)
                row.update(max_anchor_axial_drift_m=float(axial), max_anchor_lateral_drift_m=float(lateral))
                if axial > .00025 or lateral > .00040:
                    raise Rejected("rolling path would drag the initial contact along the bottle or shelf")
            final = seed.copy()
            final[checker.indices] = path[-1]
            terminal = [witnessed_height_range(checker, variant, final, pair) for variant, _ in variants]
            row["verified_axial_lowering_m"] = [min_patch_lowering(a, b) for a, b in zip(initial, terminal)]
            if min(row["verified_axial_lowering_m"]) < .004:
                raise Rejected("the palm moves but the predicted load patch does not descend by 4 mm")
            require_arm_frames(checker, seed[checker.indices], path, row)
            row["sweep"] = fixed_payload_support_sweep(checker, pair, variants, path)
        except Rejected as exc:
            row["reason"] = str(exc)
        else:
            return dict(status="lower_palm_geometry_checked", candidates=records, path_rad=path.tolist())
        finally:
            with progress.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    return dict(status="lower_palm_geometry_rejected", candidates=records)


def weighted_height(points):
    return float(np.average([p["axial_height_m"] for p in points], weights=[p["impulse_ns"] for p in points]))


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, stationary_control=False,
          rolling=False, trace_load=False, mixed_axis=False, shelf_cell_root=None):
    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    change, _, _ = detect(before, sensor_views(settled, inverse), nominal, search, model)
    report = dict(status="lower_palm_start_unverified", observation=change, arm_commands=0, closure_commands=0,
                  independent_standing=False, stationary_control=stationary_control, anchored_contact_roll=rolling)
    fit = change.get("catalog_pose")
    if not fit:
        return report
    pose = visual_matrix(fit)
    _, initial = physical_palm_contact(hold.env, target, inverse, pose)
    if not initial:
        return dict(report, reason="the original palm contact is not loaded")
    report["initial_witness"] = initial
    checker = SharedExitCheck(hold.env, target, frame, planner)
    if shelf_cell_root is not None:
        checker.shelf_arm_frames = ShelfArmFrames(checker, cell_from_verified_shelf(shelf_cell_root, nominal))
        hold.shelf_arm_frames = checker.shelf_arm_frames
    try:
        plan = plan_lower(checker, pose, model, float(hold.env.control_timestep), out / "lower_palm_candidates.jsonl",
                          rolling=rolling, mixed_axis=mixed_axis)
    except Rejected as exc:
        return dict(report, status="lower_palm_geometry_rejected", reason=str(exc))
    report["plan"] = plan
    if plan["status"] != "lower_palm_geometry_checked":
        return dict(report, status=plan["status"])

    env = hold.env
    start = matrix(target)
    side = lambda transform: float(np.arcsin(np.clip((inverse @ transform)[0, 2], -1., 1.)))
    start_side = side(start)
    before_step = env._after_simulation_step
    side_readback = []
    contact_readback = []
    loads = []

    def check_side():
        before_step()
        delta = float(np.rad2deg(side(matrix(target)) - start_side))
        side_readback.append(delta)
        if rolling:
            _, points = physical_palm_contact(env, target, inverse, pose)
            contact_readback.append(points)
        if trace_load:
            loads.append(dict(sample_load(env, target, shelf, inverse), lateral_drift_deg=delta))
        if abs(delta) > .7:
            raise Rejected("target lateral tilt exceeds 0.7 deg during lower palm motion")

    commands = np.asarray(plan["path_rad"])
    if stationary_control:
        commands = np.repeat(hold.joints_now()[None, 4:11], len(commands), axis=0)
    env._after_simulation_step = check_side
    try:
        motion = execute_checked(hold, shelf, target, commands, retain_palm_contact=True, retained_pose=start)
    finally:
        env._after_simulation_step = before_step
    obs = env.get_obs()
    after = ("after_stationary_palm_29.npz" if stationary_control else
             "after_anchored_roll_29.npz" if rolling else "after_lower_palm_29.npz")
    capture(obs, out / after, include_right_head=True)
    fresh, _, _ = observe_with_prior(before, sensor_views(obs, inverse), nominal, search, model, fit)
    report.update(motion=motion, arm_commands=motion["arm_commands"], final_observation=fresh,
                  lateral_drift_deg=side_readback)
    if rolling:
        report["live_contact_trace_initial_visual_frame"] = contact_readback
    if trace_load:
        trace = out / "offline_palm_deck_load.json"
        trace.write_text(json.dumps(dict(offline_truth_only=True, stationary_control=stationary_control,
                                         rows=loads), allow_nan=False) + "\n", encoding="utf-8")
        report["offline_load_audit"] = str(trace)
    if stationary_control:
        return dict(report, status="stationary_palm_verified" if motion["status"] == "supported_pivot_executed"
                    else "stationary_palm_guarded_stop")
    if motion["status"] != "supported_pivot_executed":
        return dict(report, status="lower_palm_guarded_stop")
    if not fresh.get("catalog_pose"):
        return dict(report, status="lower_palm_final_visual_unverified")
    _, terminal = physical_palm_contact(env, target, inverse, visual_matrix(fresh["catalog_pose"]))
    if not terminal:
        return dict(report, status="lower_palm_not_physically_supported")
    moved = weighted_height(initial) - weighted_height(terminal)
    return dict(report, status="lower_palm_contact_verified" if moved >= .004 else "lower_palm_contact_not_lowered",
                final_witness=terminal, measured_contact_lowering_m=moved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stationary-control", action="store_true")
    parser.add_argument("--anchored-roll", action="store_true")
    parser.add_argument("--mixed-axis-roll", action="store_true")
    parser.add_argument("--trace-load", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    stations = args.aligned_stations.resolve(strict=True)
    if args.mixed_axis_roll and not args.anchored_roll:
        parser.error("compound reorientation requires the verified anchored-roll checks")
    if hashlib.sha256(stations.read_bytes()).hexdigest() != ALIGNMENT_SHA256:
        parser.error("29 station calibration differs from the frozen shelf")
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        args.out.resolve(), "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(probe, planner=args.planner.resolve(strict=True), stationary_control=args.stationary_control,
                     rolling=args.anchored_roll, trace_load=args.trace_load, mixed_axis=args.mixed_axis_roll,
                     shelf_cell_root=shelf),
        published_shelf=shelf,
        aligned_stations=(stations, ALIGNMENT_SHA256))
