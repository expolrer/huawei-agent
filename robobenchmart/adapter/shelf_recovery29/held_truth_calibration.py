"""Compare signed RGB-D estimates with synchronized render-pose truth (audit only)."""

import numpy as np


OFFSET_MM = (-1.5, -.5, .5, 1.5)


def capture_offset_views(env, out, name, shelf):
    """Render the same physical state at known camera offsets; restore camera mounts."""
    import sapien

    from dataset_station import CAMERAS, as_array, capture

    ids = (*CAMERAS.values(), "right_base_camera_link")
    cameras = {uid: env.unwrapped._sensors[uid].camera for uid in ids}
    local = {uid: cam.get_local_pose().sp for uid, cam in cameras.items()}
    global_pose = {uid: cam.get_global_pose().sp.to_transformation_matrix() for uid, cam in cameras.items()}
    nominal = env.get_obs()
    result = {}
    try:
        for mm in OFFSET_MM:
            shift = shelf[:3, 1] * (mm / 1000.)
            for uid, cam in cameras.items():
                mount_from_world = local[uid].to_transformation_matrix()[:3, :3] @ global_pose[uid][:3, :3].T
                cam.set_local_pose(sapien.Pose(mount_from_world @ shift) * local[uid])
            observed = env.get_obs()
            for uid in ids:
                first, changed = (as_array(z["sensor_param"][uid]["cam2world_gl"])[0] for z in (nominal, observed))
                if (not np.allclose(changed[:3, 3] - first[:3, 3], shift, rtol=0., atol=3e-6)
                        or not np.allclose(changed[:3, :3], first[:3, :3], rtol=0., atol=1e-5)):
                    raise ValueError(f"offset camera extrinsic did not read back: {uid} {mm:+.1f} mm")
            filename = f"{name.removesuffix('.npz')}_camera_y{mm:+.1f}mm.npz"
            capture(observed, out / filename, include_right_head=True)
            result[str(mm)] = filename
    finally:
        for uid, cam in cameras.items():
            cam.set_local_pose(local[uid])
    for uid, cam in cameras.items():
        if not np.allclose(cam.get_global_pose().sp.to_transformation_matrix(), global_pose[uid], rtol=0., atol=3e-6):
            raise RuntimeError(f"offset calibration could not restore the original camera: {uid}")
    return result


def reference_axis_local(target, asset):
    import trimesh

    from scene_alignment_audit import mesh_in_actor_frame

    observed, shapes = mesh_in_actor_frame(target)
    catalog = trimesh.load(asset, force="scene").to_mesh()
    delta = np.max(abs(observed.bounds - catalog.bounds))
    axis_center = np.array([0., 0., .5 * observed.bounds[:, 2].sum()])
    if (not np.isfinite(delta) or delta > .0003
            or abs(observed.bounds[:, :2].mean(axis=0)).max() > .0003):
        return dict(status="render_frame_not_verified", bounds_error_m=float(delta), shapes=shapes)
    return dict(status="render_frame_verified", bounds_error_m=float(delta), shapes=shapes,
                center_actor_m=axis_center.tolist())


def compare_centers(fit_center, fit_axis, actor_frame, captures):
    result = dict(status="no_synchronized_absolute_depth_audit", motion_authorized=False, rows=[])
    if actor_frame["status"] != "render_frame_verified":
        return dict(result, reason="actual target render frame and catalog do not agree")
    center = np.asarray(fit_center, dtype=float)
    axis = np.asarray(fit_axis, dtype=float)
    local = np.r_[actor_frame["center_actor_m"], 1.]
    for row in captures:
        moment = np.asarray(row["actor_shelf"], dtype=float)
        if moment.shape != (4, 4) or not np.isfinite(moment).all() or not np.allclose(moment[3], (0., 0., 0., 1.)):
            raise ValueError("invalid synchronized simulation render pose")
        reference = (moment @ local)[:3]
        error = center - reference
        turn = np.rad2deg(np.arccos(np.clip(axis @ moment[:3, 2], -1., 1.)))
        result["rows"].append(dict(frame=row["frame"], reference_center_shelf_m=reference.tolist(),
                                   center_error_m=error.tolist(), signed_axis_error_deg=float(turn)))
    if len(captures) != 3:
        return dict(result, reason="requires exactly three matching captures used by the fusion")
    ref = np.asarray([row["reference_center_shelf_m"] for row in result["rows"]])
    y_max = max(abs(row["center_error_m"][1]) for row in result["rows"])
    result.update(status="synchronized_absolute_depth_observed", peak_absolute_depth_error_m=y_max,
                  center_motion_across_captures_m=float(np.linalg.norm(ref[:, None, :] - ref[None, :, :], axis=2).max()),
                  absolute_calibration_certified=False)
    return result
