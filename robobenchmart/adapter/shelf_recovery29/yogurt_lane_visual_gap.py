"""Compare paired depth-based bottle geometry without commanding the arm."""

import json
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from cola_supported_pivot import collision_support_points
from full_shelf_recovery_probe import checked
from radial_pose import upright_to
from rear_depth_fusion_audit import centered_depth, fuse
from recovery import Rejected
from shelf_arm_frames import cell_from_verified_shelf
from short_bottle_upright_audit import read_views
from verified_shelf_variant import SHA


def shelf_pose(fit, vertices, floor, yaw_deg):
    r = upright_to(fit["upright"]) @ Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    pose = np.eye(4)
    pose[:3, :3] = r
    pose[:2, 3] = fit["origin_m"][:2]
    pose[2, 3] = floor - np.min(vertices @ r[2])
    return pose


def summarize_gaps(rows):
    failed = [row for row in rows if row["status"] != "separated"]
    gaps = [row["gap_m"] for row in rows if row["status"] == "separated"]
    if failed:
        worst = max(failed, key=lambda r: max((w["depth_m"] for w in r.get("contacts", [])), default=-1.))
    else:
        worst = min(rows, key=lambda r: r["gap_m"])
    return dict(checked=len(rows), unsafe=len(failed), tightest_separated_gap_m=min(gaps, default=None),
                worst=worst)


def paired_sweep(front, rear, compare, direction):
    offsets = [(x, y) for x, y in product((-.001, 0., .001), repeat=2)]
    cases = {"nominal": [((0., 0.), (0., 0.))], "front_only": [(d, (0., 0.)) for d in offsets],
             "independent": list(product(offsets, offsets))}
    result = {}
    for stage, motion in (("at_rest", (0., 0.)),
                          ("existing_inward_025", .00025 * np.asarray(direction)),
                          ("lateral_025", (.00025 * np.sign(direction[0]), 0.)),
                          ("toward_aisle_025", (0., -.00025))):
        result[stage] = {}
        for name, pairs in cases.items():
            rows = []
            for df, dr in pairs:
                f, r = front.copy(), rear.copy()
                f[:2, 3] += np.asarray(df) + motion
                r[:2, 3] += dr
                rows.append(dict(front_offset_xy_m=df, rear_offset_xy_m=dr, **compare(f, r)))
            result[stage][name] = summarize_gaps(rows)
    return result


def audit_visual_lane(scan, frame, out, nominal, model, published, bodies, direction, *, frozen_frame=None):
    import mplib
    from dsynth.planning.utils import SapienPlanningWorldV2
    from mplib.collision_detection.fcl import CollisionObject, FCLObject

    from cherry_contact_audit29 import pair_gap

    if frozen_frame is None:
        if scan["status"] != "head_acquisition_complete" or len(scan["accepted"]) != 2:
            raise Rejected("paired clearance requires both stationary RGB-D views")
        files = [row["file"] for row in scan["accepted"]]
    else:
        files = [frozen_frame]
    views = {}
    for i, filename in enumerate(files):
        measured = centered_depth(read_views(out / filename, np.linalg.inv(frame)), .001)
        views.update({f"{i}:{k}": v for k, v in measured.items()})
    shelf = json.loads(checked(published / "manifest.json", SHA["manifest.json"]))
    floor = cell_from_verified_shelf(published, nominal).floor
    poses, fits, geometries, yaws = {}, {}, {}, {}
    for role, depth_row in (("front", 1), ("second", 2)):
        entry, = (r for r in shelf["placement_records"]
                  if (r["level"], r["column"], r["row"]) == (4, 12, depth_row))
        crop = np.asarray([entry["collision_min_m"], entry["collision_max_m"]], dtype=float)
        if role == "front":
            crop = nominal.copy()
            crop[1, 1] = nominal[:, 1].mean()
        crop[0, 2] += .015
        fit = fuse(views, crop, model, floor)
        estimate = fit.get("deck_sensitivity", {}).get("0.0", {})
        if "fit" not in estimate:
            return dict(status="paired_fit_not_observable", role=role, diagnostic=fit,
                        motion_authorized=False, head_pose_captures=len(files))
        obj = SapienPlanningWorldV2.convert_physx_component(bodies[role])
        if obj is None:
            raise Rejected("physical stock collision geometry unavailable")
        # Read local collision shapes only. No live actor pose enters the depth-based hypotheses.
        geometries[role] = (tuple(s.get_collision_geometry() for s in obj.shapes), obj.shape_poses)
        hull = collision_support_points(SimpleNamespace(shapes=obj.shapes, offsets=obj.shape_poses))
        yaws[role] = float(entry["yaw_deg"])
        poses[role] = shelf_pose(estimate["fit"], hull, floor, yaws[role])
        fits[role] = dict(fit=estimate["fit"], unique_points=fit["unique_points"], crop_samples=fit["crop_samples"])

    def at(role, pose):
        shapes, offsets = geometries[role]
        quat = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
        return FCLObject(role, mplib.Pose(p=pose[:3, 3], q=quat), [CollisionObject(s) for s in shapes], offsets)

    def compare(front, second):
        return pair_gap(at("front", front), at("second", second), np.eye(4))

    def audit_truth():
        reference = scan.get("offline_stock_pose_by_capture", {})
        return {file: compare(np.array(v["front"]), np.array(v["second"])) for file, v in reference.items()}

    sweep = paired_sweep(poses["front"], poses["second"], compare, direction)
    return dict(status="paired_collision_geometry_audited", motion_authorized=False,
                head_pose_captures=len(files),
                fits=fits, shelf_yaw_prior_deg=yaws, shelf_pose_rgbd={k: v.tolist() for k, v in poses.items()},
                swept=sweep, offline_truth_reference_only=audit_truth())
