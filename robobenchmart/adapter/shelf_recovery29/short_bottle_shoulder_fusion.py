"""Audit whether static head views add new geometry at short-bottle grip bands."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from close_refit import rgb_bins
from full_shelf_contact_bump96 import detect_grasp_target
from full_shelf_visual_probe import points_and_pixels
from radial_pose import DepthView, RadialProfile, upright_to
from recovery import Rejected
from short_bottle_trial96 import outward_refit
from short_bottle_upright_audit import read_views


def distinct_points(points, *, minimum_m=.001):
    if not len(points):
        return np.empty((0, 3))
    taken = np.zeros(len(points), dtype=bool)
    suppressed = np.zeros(len(points), dtype=bool)
    tree = cKDTree(points)
    for index, point in enumerate(points):
        if not suppressed[index]:
            taken[index] = True
            suppressed[tree.query_ball_point(point, minimum_m)] = True
    return points[taken]


def axis_coordinates(points, pose):
    relative = points - pose["origin_m"]
    direction = np.asarray(pose["upright"])
    height = relative @ direction
    radius = np.linalg.norm(relative - height[:, None] * direction, axis=1)
    return np.c_[height, radius]


def band_evidence(points, pose, length):
    h = axis_coordinates(points, pose)[:, 0]
    bands = {}
    for fraction in (.76, .81, .86):
        d = h - fraction * length
        lower = int(np.count_nonzero((d >= -.012) & (d <= -.002)))
        upper = int(np.count_nonzero((d >= .002) & (d <= .012)))
        nearby = int(np.count_nonzero(abs(d) < .022))
        bands[str(fraction)] = dict(points_below=lower, points_above=upper, points_nearby=nearby,
                                    axial_gate=lower >= 4 and upper >= 4 and nearby >= 12)
    return bands


def fuse_supported_patches(reference, labels, captures, crop, pose, model):
    if len(reference) < 30 or len(labels) != len(reference):
        raise Rejected("original target patch is not connected to sufficient labeled RGB-D pixels")
    tree = cKDTree(reference)
    surface = model.support_points(96) @ upright_to(pose["upright"]).T + pose["origin_m"]
    base = distinct_points(reference)
    additions, view_rows = [base], []
    for name, view in captures:
        depth, _, k, tf = view
        support = DepthView.measured(depth, k, np.linalg.inv(tf)).conflict(surface)
        row = dict(view=name, predicted_surface_depth=support, accepted_points=0)
        view_rows.append(row)
        if support is None or support["conflict_rate"] > .10:
            continue
        try:
            pts, rgb, _ = points_and_pixels({name: view}, crop)
        except Rejected as exc:
            row["reason"] = str(exc)
            continue
        distances, neighbors = tree.query(pts, k=5)
        compatible = ((rgb_bins(rgb)[:, None] == labels[neighbors]) & (distances <= .010)).any(axis=1)
        mask = compatible & (model.residual(axis_coordinates(pts, pose)) <= .003)
        additions.append(pts[mask])
        row["accepted_points"] = int(mask.sum())
    fused = distinct_points(np.concatenate(additions))
    report = dict(status="shoulder_depth_fusion_audited", original_unique=len(base), fused_unique=len(fused),
                unique_added=len(fused) - len(base), original_bands=band_evidence(base, pose, model.z[-1]),
                fused_bands=band_evidence(fused, pose, model.z[-1]), views=view_rows,
                robot_commands=0, motion_authorized=False)
    return report, fused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--report-sha256", required=True)
    args = parser.parse_args()
    payload = args.report.read_bytes()
    if hashlib.sha256(payload).hexdigest() != args.report_sha256:
        parser.error("head-only source report does not match its immutable digest")
    trial, = json.loads(payload)["trials"]
    outcome = trial["active_view"]
    head = outcome["head_shoulder"]
    if (trial["case"] != "YogurtDrinkBottle" or head["status"] != "head_acquisition_complete"
            or not head["accepted"] or outcome["closure_commands"] != 0
            or head["peak_target_shift_m"] > .0001 or head["peak_target_turn_deg"] > .1):
        parser.error("fusion requires stationary and independently checked head-only captures")
    path = args.report.parent / (trial["case"] + "_" + trial["impulse"])
    inv = np.asarray(trial["shelf_from_world"], dtype=float)
    model = RadialProfile.from_glb(args.asset)
    initial, settled = (read_views(path / n, inv) for n in ("upright.npz", "disturbed_080.npz"))
    nominal, search = (np.asarray(trial[k], dtype=float) for k in ("nominal_box_shelf_m", "search_box_shelf_m"))
    _, _, crop = outward_refit(initial, settled, nominal, search, model)
    fresh, pixels, reference = detect_grasp_target(initial, settled, nominal, crop, model, connected_depth_refit=True)
    pose = fresh.get("catalog_pose")
    if pose is None:
        parser.error("reference depth no longer resolves the selected bottle")
    labels = rgb_bins(np.asarray([settled[cam][1][y, x] for cam, y, x in pixels]))
    captures = []
    hashes = {}
    for accepted in head["accepted"]:
        filename = accepted["file"]
        file = path / filename
        other = read_views(file, inv)
        hashes[filename] = hashlib.sha256(file.read_bytes()).hexdigest()
        captures.extend((filename + "/" + name, other[name]) for name in ("head", "right_head"))
    output, _ = fuse_supported_patches(reference, labels, captures, crop, pose, model)
    print(json.dumps(dict(output, source_sha256=args.report_sha256, capture_sha256=hashes), allow_nan=False))


if __name__ == "__main__":
    main()
