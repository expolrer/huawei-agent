"""Plan and score open-gripper RGB-D views independently of a grasp pose."""

from itertools import product

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from close_refit import depth_points, rgb_bins, template_colors
from dataset_station import as_array
from pregrasp_check import load_planner, validate_path
from radial_pose import AmbiguousFit, DepthView, RadialProfile, axes, estimate
from recovery import Rejected


def look_at(position, center, roll_degrees=0.):
    forward = np.asarray(center) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    axes = np.column_stack((right, np.cross(forward, right), forward))
    t = np.eye(4)
    t[:3, :3] = axes @ Rotation.from_euler("z", roll_degrees, degrees=True).as_matrix()
    t[:3, 3] = position
    return t


def choose_view(env, frame, points, world_from_camera, frozen_file, side, end_axis=None, *, max_path_commands=None):
    import mplib

    b = env.unwrapped
    planner = load_planner(env, frozen_file)
    pp = planner.planner
    world = pp.planning_world
    palm = next(link for link in b.agent.robot.get_links() if link.name == "gripper_link")
    palm_from_cv = np.linalg.solve(palm.pose.sp.to_transformation_matrix(), world_from_camera)
    full = as_array(b.agent.robot.get_qpos()).reshape(-1)[4:].astype(float)
    indices = pp.move_group_joint_indices
    start = full[indices]
    mask = np.ones(len(full), dtype=bool)
    mask[indices] = False
    center = np.median(points, axis=0)
    attempts = []
    if end_axis is None:
        candidates = (([side * dx, -.23, z], roll)
                      for dx, z, roll in product((.14, .09), (.08, .13), (0., 90., -90.)))
        end_normal = None
    else:
        middle, axis, length = end_axis
        end_normal = side * axis
        center = middle + end_normal * length / 2
        candidates = ((normal * end_normal + [0., dy, dz], roll)
                      for (normal, dy, dz), roll in product(
                          ((.18, -.055, .10), (.14, -.025, .14), (.12, -.11, .15),
                           (.12, -.045, .19), (.09, -.06, .19)), (0., 90., -90.)))
    for offset, roll in candidates:
        offset = np.asarray(offset)
        alignment = float(end_normal @ (offset / np.linalg.norm(offset))) if end_normal is not None else None
        if alignment is not None and alignment < .28:
            continue
        wrist = look_at(center + offset, center, roll)
        goal_matrix = frame @ wrist @ np.linalg.inv(palm_from_cv)
        q = Rotation.from_matrix(goal_matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
        goal = mplib.Pose(p=goal_matrix[:3, 3], q=q)
        local = planner.world_from_plan.inv() * goal
        world.set_qpos_all(start)
        if world.check_collision():
            raise Rejected("wrist view starts in collision")
        status, solution = pp.IK(local, full.copy(), mask, n_init_qpos=24, return_closest=True)
        if status == "Success":
            result = pp.plan_qpos([solution], full.copy(), time_step=b.control_timestep,
                                  planning_time=1.5, rrt_range=.06, simplify=True)
            status = result["status"]
            if status == "Success":
                check = validate_path(b, planner, full, indices, start, result, goal)
                if check["status"] == "pregrasp_validated_without_execution":
                    if max_path_commands is not None and len(check["arm_path"]) > max_path_commands:
                        attempts.append(dict(offset_m=offset.tolist(), roll_deg=roll,
                                             path_commands=len(check["arm_path"]), detail="observation route too long"))
                        continue
                    expected = frame @ wrist
                    return dict(status="view_path_verified", arm_path=check["arm_path"],
                                world_from_camera_cv=expected.tolist(), view_side=side, attempts=attempts,
                                end_view_cosine=alignment,
                                look_slot_m=center.tolist(), command_offset_slot_m=offset.tolist(),
                                swept_collision_samples=check["swept_collision_samples"],
                                max_velocity_rad_s=check["max_velocity_rad_s"],
                                max_accel_rad_s2=check["max_accel_rad_s2"])
                status = check["detail"]
        attempts.append(dict(offset_m=offset.tolist(), roll_deg=roll, detail=str(status)))
    return dict(status="no_view_path", view_side=side, attempts=attempts)


def unsigned_end_axis(out, frame, asset):
    points, centers, views, _, model = fuse_wrist(out, frame, asset, [])
    height = model.z[-1]
    try:
        origin, axis, _ = estimate(points, model, centers, False, views)
        middle = origin + axis * height / 2.
    except AmbiguousFit as err:
        plausible = [h for h in err.hypotheses
                     if h["views"] and all(v["conflict_rate"] <= .16 for v in h["views"])]
        if not plausible:
            raise Rejected("no depth-consistent unsigned axis") from err
        best = min(plausible, key=lambda h: h["error_m"])
        axis = np.array(best["upright"])
        middle = np.array(best["origin_m"]) + axis * height / 2.
        for h in plausible:
            if h["error_m"] > best["error_m"] + .00065:
                continue
            u = np.array(h["upright"])
            if abs(u @ axis) < .96 or np.linalg.norm(np.array(h["origin_m"]) + u * height / 2. - middle) > .010:
                raise Rejected("not enough agreement to locate both ends of the package") from err
    if axis[1] < 0.:
        axis = -axis
    return middle, axis, height


def end_depth_support(out, frame, scan, end_axis, radius):
    """Count visible projection pixels; agreement alone does not label an end."""
    middle, axis, length = end_axis
    u, v = axes(axis)
    t = np.linspace(0., 2 * np.pi, 24, endpoint=False)
    ring = radius * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)
    disc = np.vstack((np.zeros((1, 3)), *(ring * r for r in (.2, .4, .6, .8))))
    with np.load(out / scan, allow_pickle=False) as obs:
        camera_from_slot = np.linalg.solve(obs["wrist_world_from_camera_cv"], frame)
        k, depth = obs["wrist_intrinsic_cv"], obs["wrist_depth_m"]
        report = {}
        for side in (-1, 1):
            xyz = disc + middle + side * axis * length / 2.
            cam = xyz @ camera_from_slot[:3, :3].T + camera_from_slot[:3, 3]
            pix = cam @ k.T
            coords = np.rint(pix[:, :2] / np.maximum(pix[:, 2:3], 1e-8)).astype(int)
            keep = ((cam[:, 2] > .07) & (coords[:, 0] >= 0) & (coords[:, 0] < depth.shape[1])
                    & (coords[:, 1] >= 0) & (coords[:, 1] < depth.shape[0]))
            coords, idx = np.unique(coords[keep], axis=0, return_index=True)
            measured = depth[coords[:, 1], coords[:, 0]]
            predicted = cam[keep][idx, 2]
            valid = measured > 0
            residual = measured[valid] - predicted[valid]
            report[str(side)] = dict(projected_pixels=len(coords), valid_pixels=int(valid.sum()),
                                     near_end_pixels=int(np.sum(abs(residual) <= .008)),
                                     occluded_pixels=int(np.sum(residual < -.008)))
        return report


def fuse_wrist(out, frame, asset, scans, reference="after"):
    """Filter new points against the identified target's color and prior depth."""
    profile = RadialProfile.from_glb(asset)
    local = np.linalg.inv(frame)
    original_name = f"{reference}.npz"
    with np.load(out / "visual_points.npz", allow_pickle=False) as points, \
            np.load(out / original_name, allow_pickle=False) as original:
        prior = points[reference]
        palette = template_colors(original, prior, local)
    tree = cKDTree(prior)
    combined = [prior]
    views = []
    centers = []
    counts = {}
    # The varying wrist ray origins provide independent free-space evidence.
    for name in (original_name, *scans):
        with np.load(out / name, allow_pickle=False) as obs:
            for label in (("head", "wrist") if name == original_name else ("wrist",)):
                cloud, rgb, t = depth_points(obs, label, local)
                centers.append(t[:3, 3])
                views.append(DepthView.measured(obs[label + "_depth_m"], obs[label + "_intrinsic_cv"],
                                                np.linalg.inv(t)))
                if name == original_name:
                    continue
                near = tree.query(cloud)[0] < min(.045, profile.radius.max() * 1.4)
                bins = rgb_bins(rgb)
                keep = near & (palette[bins] > .075) & (bins != 12)
                counts[name] = int(keep.sum())
                if keep.sum() >= 35:
                    combined.append(cloud[keep])
    fused = np.concatenate(combined)
    fused = fused[np.unique(np.floor(fused / .0025).astype(int), axis=0, return_index=True)[1]]
    return fused, centers, views, counts, profile
