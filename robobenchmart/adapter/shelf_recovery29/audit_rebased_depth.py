"""Read signed bottle fit repeatability from the two frozen RGB-D run captures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from close_refit import depth_points, rgb_bins
from full_shelf_visual_probe import points_and_pixels
from post_close import refit_signed_held_can
from radial_pose import RadialProfile
from short_bottle_observation_audit import HeldFrames


def static_post_readback(frames, inverse, mesh_path):
    import trimesh

    mesh = trimesh.load(mesh_path, force="scene").to_mesh()
    all_faces = mesh.triangles
    # This is the known outside face of the same collision post checked in the route audit.
    reference = -.2624
    x_min, x_max = 1.2134, 1.2335
    mask = ((abs(all_faces[:, :, 1] - reference).max(axis=1) < .000025)
            & (all_faces[:, :, 0].min(axis=1) >= x_min - .0002)
            & (all_faces[:, :, 0].max(axis=1) <= x_max + .0002)
            & (abs(mesh.face_normals[:, 1]) > .99))
    post = all_faces[mask]
    if not len(post):
        raise ValueError("the named static post is missing from the verified shelf mesh")
    plane = float(np.median(post[:, :, 1]))
    # Exclude mesh edges, shelf lips, and lower faces from the depth stripe.
    low, high = 1.30, 1.50
    if post[:, :, 2].min() > low or post[:, :, 2].max() < high:
        raise ValueError("verified post does not span the static stripe")
    rows = []
    for path in frames:
        with np.load(path, allow_pickle=False) as capture:
            for camera in ("head", "right_head", "wrist"):
                points, _, t = depth_points(capture, camera, inverse, pixel_center=.5)
                roi = ((points[:, 0] > x_min + .003) & (points[:, 0] < x_max - .003)
                       & (points[:, 2] > low) & (points[:, 2] < high))
                values = points[roi, 1] - plane
                values = values[abs(values) <= .005]
                row = dict(frame=Path(path).name, camera=camera, post_points=len(values),
                           post_facing_camera=bool(t[1, 3] < plane - .02))
                if row["post_points"] >= 12 and row["post_facing_camera"]:
                    row.update(median_bias_m=float(np.median(values)),
                               p90_absolute_bias_m=float(np.quantile(abs(values), .9)))
                rows.append(row)
    return dict(mesh_sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest(), reference_plane_y_m=plane,
                stripe_observations=rows, checks_fixture_only=True, motion_authorized=False)


def audit(path, digest, station, host, post_mesh=None, midpoint_probe=False):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("archived recovery evidence changed")
    doc = json.loads(raw)
    trial, = doc["trials"]
    if (doc["aligned_stations_sha256"] != station or trial["case"] != "YogurtDrinkBottle"
            or trial["slot"] != [4, 12, 1] or trial["impulse"] != "yogurt_side_impulse_1.00"):
        raise ValueError("expected the same original bottle and fixed station")
    physical = trial["active_view"]["physical"]
    pivot = physical["cola_supported_pivot"]
    directory = path.parent / f"{trial['case']}_{trial['impulse']}"
    if host == "29":
        evidence = state = pivot["first_aisle_relocation"]["lateral_lead"]
        capture_dir = directory / "rebased_aisle/lateral_lead"
        seed = np.asarray(pivot["reviewed_third_stage"]["physical"]["reached_pose_shelf"])
    else:
        # The earlier independent 96 trial records the original signed three-view seed.
        evidence, state = physical, pivot
        capture_dir = directory
        seed = None
    views = evidence["after_nudge_views"]
    if (views["status"] != "head_acquisition_complete" or len(views["accepted"]) != 2
            or views["peak_target_shift_m"] > .0001 or views["peak_target_turn_deg"] > .05
            or views["peak_arm_drift_rad"] > .001 or state["release_commands"]
            or not state["last_support_substep"]["touching_deck"]):
        raise ValueError("depth replay needs two verified stationary views at the supported grasp")
    inv = np.asarray(trial["shelf_from_world"])
    old = evidence["fused_after_nudge_refit"]
    with np.load(directory / "upright.npz", allow_pickle=False) as z:
        baseline = {}
        for camera in ("head", "right_head", "wrist"):
            k = z[camera + "_intrinsic_cv"].copy()
            k[:2, 2] -= .5
            baseline[camera] = (z[camera + "_depth_m"], z[camera + "_rgb"], k,
                                inv @ z[camera + "_world_from_camera_cv"])
    _, colors, _ = points_and_pixels(baseline, np.asarray(trial["nominal_box_shelf_m"]))
    palette = np.bincount(rgb_bins(colors), minlength=13)
    if not palette.sum():
        raise ValueError("missing target color template")
    asset = Path(doc["catalog_source"]["path"])
    height = RadialProfile.from_glb(asset).z[-1]
    if seed is None:
        current = pivot["independent_held_fit"]
        center, axis = (np.asarray(current[key]) for key in ("center_slot_m", "signed_axis_slot"))
    else:
        axis = seed[:3, 2]
        center = seed[:3, 3] + .5 * height * axis
    prior = dict(status="signed_axis_tracked", final=dict(center=center, signed_axis=axis,
                                                          color_signature=palette / palette.sum(), tick=80))
    names = tuple(capture_dir / row["file"] for row in views["accepted"])
    frames = HeldFrames(directory, closed=capture_dir / "cola_pivot_after.npz")
    refit = refit_signed_held_can(frames, np.linalg.inv(inv), asset, prior, extra_observations=names,
                                 depth_profile_audit=True)
    if refit["status"] != "signed_held_refit" or old["status"] != "signed_held_refit":
        raise ValueError(f"replay cannot compare the original and new signed fit: {refit}")
    delta = np.asarray(refit["center_slot_m"]) - old["center_slot_m"]
    result = dict(host=host, source_sha256=digest, sensor_only=True, commands=0, signed_refit=refit,
                  center_change_from_run_m=delta.tolist(),
                  frames_sha256={str(name): hashlib.sha256((frames / name).read_bytes()).hexdigest()
                                 for name in ("shared_before_close_rgbd.npz", "shared_closed_rgbd.npz", *names)})
    if post_mesh:
        result["static_post_reference"] = static_post_readback((frames / "shared_closed_rgbd.npz", *names), inv,
                                                               post_mesh)
    if midpoint_probe:
        truth = evidence["offline_absolute_depth_check"]
        if truth["status"] != "synchronized_absolute_depth_observed" or len(truth["rows"]) != 3:
            raise ValueError("midpoint comparison requires the same three synchronized simulator truth frames")
        corrected = refit_signed_held_can(frames, np.linalg.inv(inv), asset, prior, extra_observations=names,
                                         integer_mm_midpoint_probe=True)
        if corrected["status"] != "signed_held_refit":
            raise ValueError(f"midpoint refit did not pass the original visual checks: {corrected}")
        raw_center = np.asarray(refit["center_slot_m"])
        new_center = np.asarray(corrected["center_slot_m"])
        measured = []
        for row in truth["rows"]:
            center_truth = np.asarray(row["reference_center_shelf_m"])
            measured.append(dict(frame=row["frame"], original_error_m=(raw_center - center_truth).tolist(),
                                 midpoint_error_m=(new_center - center_truth).tolist()))
        result["midpoint_probe"] = dict(rows=measured, corrected_refit=corrected,
            original_peak_absolute_y_error_m=max(abs(x["original_error_m"][1]) for x in measured),
            midpoint_peak_absolute_y_error_m=max(abs(x["midpoint_error_m"][1]) for x in measured),
            online_pipeline_changed=False, motion_authorized=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--station", required=True)
    parser.add_argument("--host", required=True, choices=("29", "96"))
    parser.add_argument("--static-post-mesh", type=Path)
    parser.add_argument("--integer-mm-midpoint-probe", action="store_true")
    options = parser.parse_args()
    print(json.dumps(audit(options.report, options.sha256, options.station, options.host,
                           options.static_post_mesh, options.integer_mm_midpoint_probe), allow_nan=False))
