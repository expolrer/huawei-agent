"""Screen small wrist unload paths from a saved measured wine grip."""

import argparse
from functools import partial
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection

from carry_check import contact_depths
from full_shelf_recipe_close96 import solve_palm_translation
from full_shelf_recovery_probe import checked, matrix
from full_shelf_visual_probe import run
from grounded_release_fixture29 import STATION_SHA, check_live_opening, wait_for_stock_rest
from payload_geometry import visual_matrix
from recovery import Rejected
from screen_roll_release96 import outward_retreat_ik
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf


def blend(stroke, ramp_down_start=.0015, ramp_down_end=.0035):
    start = np.minimum(stroke / .00035, 1.)
    finish = np.clip((ramp_down_end - stroke) / (ramp_down_end - ramp_down_start), 0., 1.)
    return start * (finish**2 * (3. - 2. * finish))


def part_vertices(item):
    frame = item.pose.to_transformation_matrix()
    parts = []
    for obj, transform in zip(item.shapes, item.shape_poses, strict=True):
        shape = obj.get_collision_geometry()
        kind = type(shape).__name__
        faces = None
        if kind in ("Convex", "BVHModel"):
            points = np.asarray(shape.get_vertices(), dtype=float)
            if kind == "BVHModel":
                faces = np.array([[face[0], face[1], face[2]] for face in shape.get_faces()], dtype=int)
        elif kind == "Box":
            points = np.asarray(list(product((-.5, .5), repeat=3))) * np.asarray(shape.side)
        else:
            raise Rejected(f"cannot measure exact convex overlap for {type(shape).__name__}")
        m = frame @ transform.to_transformation_matrix()
        parts.append((points @ m[:3, :3].T + m[:3, 3], faces))
    return parts


def convex_overlap_mm3(left, right):
    """Measure exact convex intersection for a pair of modeled collision parts."""
    origin = np.asarray(left).mean(axis=0)
    a, b = (ConvexHull((np.asarray(v) - origin) * 1000.).equations for v in (left, right))
    planes = np.unique(np.round(np.vstack((a, b)), 10), axis=0)
    normals, extents = planes[:, :3], planes[:, 3]
    solution = linprog([0., 0., 0., -1.], A_ub=np.c_[normals, np.linalg.norm(normals, axis=1)],
                       b_ub=-extents, bounds=[(None, None)] * 4, method="highs")
    if not solution.success:
        raise Rejected("failed to compute an interior witness for the collision parts")
    if solution.x[-1] <= 1.e-6:
        return 0.
    points = HalfspaceIntersection(planes, solution.x[:3]).intersections
    return float(ConvexHull(points).volume)


def embedded_triangle_area_mm2(vertices, faces, solid):
    """Clip the actual surface triangles to a convex collision piece."""
    center = solid.mean(axis=0)
    polyhedron = ConvexHull((solid - center) * 1000.).equations
    planes = np.unique(np.round(polyhedron, 10), axis=0)
    n, d = planes[:, :3], planes[:, 3]
    triangles = (vertices[faces] - center) * 1000.
    signed = triangles @ n.T + d
    candidates = ~np.any(np.min(signed, axis=1) > 1e-8, axis=1)
    area = 0.
    for triangle in triangles[candidates]:
        polygon = triangle
        for normal, offset in zip(n, d):
            ds = polygon @ normal + offset
            if np.all(ds <= 0.):
                continue
            new = []
            for i, (a, da) in enumerate(zip(polygon, ds)):
                j = (i + 1) % len(polygon)
                if da <= 0.:
                    new.append(a)
                if (da <= 0.) != (ds[j] <= 0.):
                    new.append(a + (polygon[j] - a) * (da / (da - ds[j])))
            if len(new) < 3:
                break
            polygon = np.asarray(new)
        else:
            area += .5 * np.linalg.norm(np.cross(polygon[1:-1] - polygon[0], polygon[2:] - polygon[0]), axis=1).sum()
    return float(area)


def overlap_pair(finger, payload):
    a, fa = finger
    b, fb = payload
    # The bounding boxes only skip provably disjoint pairs.
    separated = bool(np.any(np.maximum(a.min(axis=0), b.min(axis=0)) >
                            np.minimum(a.max(axis=0), b.max(axis=0)) + 1.e-8))
    if fa is None and fb is None:
        return dict(metric="convex_volume_mm3", value=0. if separated else convex_overlap_mm3(a, b))
    if fa is not None and fb is None:
        return dict(metric="embedded_finger_surface_mm2", value=0. if separated else embedded_triangle_area_mm2(a, fa, b))
    if fb is not None and fa is None:
        return dict(metric="embedded_payload_surface_mm2", value=0. if separated else embedded_triangle_area_mm2(b, fb, a))
    raise Rejected("both parts use triangle meshes; convex volume is not an exact overlap metric")


def finger_overlap_metrics(checker, payload_parts):
    fingers = {item.name: part_vertices(item) for item in checker.pp.robot.get_fcl_model().get_collision_objects()
               if item.name in ("l_gripper_finger_link", "r_gripper_finger_link")}
    if len(fingers) != 2:
        raise Rejected("could not identify the two exact finger collision models")
    return {name: [overlap_pair(a, b) for a in parts for b in payload_parts] for name, parts in fingers.items()}


def overlap_diagnostic(checker, observed, measured, all_offsets):
    result = []
    shifts = list(product((-.001, 0., .001), repeat=2)) if all_offsets else [(-.001, -.001), (0., 0.)]
    for dx, dy in shifts:
        pose = observed.copy()
        pose[:2, 3] += [dx, dy]
        rows = []
        for opening in (0., .00002, .00004, .00008, .00016, .00024, .00040, .00080):
            q = measured.copy()
            q[checker.jaws] += opening
            checker.place(pose, q)
            hits = contact_depths(checker.world)
            payload_parts = part_vertices(checker.world.get_object(checker.label))
            pairs = finger_overlap_metrics(checker, payload_parts)
            rows.append(dict(delta_m=opening, jaw_positions_m=q[checker.jaws].tolist(),
                             per_part_overlap=pairs,
                             contacts=[dict(pair=list(pair), depth_m=depth) for pair, depth in hits.items()]))
        worst_growth = {}
        for finger in ("l_gripper_finger_link", "r_gripper_finger_link"):
            values = np.asarray([[r["value"] for r in s["per_part_overlap"][finger]] for s in rows])
            worst_growth[finger] = float(np.max(np.diff(values, axis=0), initial=0.))
        result.append(dict(pose_shift_m=[dx, dy], samples=rows, max_part_growth=worst_growth))
    return result


def scan(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, published, reference,
         volume_audit, all_offsets):
    result = dict(status="no_reviewed_wrist_unload", issued_arm_commands=0, issued_jaw_commands=0, trials=[])
    result["stock_gate"] = wait_for_stock_rest(hold)
    if result["stock_gate"]["status"] != "quiet_stock_baseline_verified":
        return dict(result, reason="stock did not settle")
    frame = matrix(shelf)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    cell = cell_from_verified_shelf(published, nominal)
    checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    state = reference["live_motion_reference"]
    if list(checker.indices) != state["arm_indices"] or list(checker.jaws) != state["jaw_indices"]:
        raise ValueError("archived measured joint ordering does not match the current asset")
    live = np.asarray(state["measured_planner_joints"], dtype=float)
    latched = np.asarray(state["latched_arm_rad"], dtype=float)
    jaw0 = np.asarray(state["first_jaw_target_m"], dtype=float)
    jaw1 = np.asarray(state["open_jaw_target_m"], dtype=float)
    fixed = np.ones(len(checker.start), dtype=bool)
    fixed[np.r_[checker.indices, checker.jaws]] = False
    if (live.shape != checker.start.shape or not np.isfinite(live).all()
            or np.max(abs(live[fixed] - checker.start[fixed]), initial=0.) > .00025
            or np.max(abs(live[checker.indices] - latched)) > .005):
        raise Rejected("archived measured arm or fixed station differs")
    observed = visual_matrix(reference["before_open_rgbd"]["catalog_pose"])
    observed[:3, 3] = reference["before_open_grounded_rgbd"]["origin_shelf_m"]
    if volume_audit:
        try:
            return dict(result, status="original_part_overlap_diagnosed",
                        overlap=overlap_diagnostic(checker, observed, live, all_offsets))
        except Rejected as exc:
            return dict(result, reason=str(exc))
    open_end = float(jaw1.mean())
    closed = live.copy()
    closed[checker.indices] = latched
    opened = closed.copy()
    opened[checker.jaws] = open_end
    try:
        retreat = outward_retreat_ik(checker, observed, opened, distance_m=.025)
    except Rejected as exc:
        return dict(result, reason=str(exc))
    opening = np.linspace(jaw0, jaw1, int(np.ceil(np.max(jaw1 - jaw0) / .00004)) + 1)
    stroke = opening.mean(axis=1) - opening[0].mean()
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(live)
    palm = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    dt = float(hold.env.control_timestep)
    settings = [(0., 0.), (.20, 0.), (-.20, 0.), (0., .20), (0., -.20),
                (.20, .25), (.20, -.25), (-.20, .25), (-.20, -.25),
                (.40, 0.), (-.40, 0.), (0., .40), (0., -.40)]
    result["opening_samples"] = len(opening)
    for y, z in settings:
        entry = dict(palm_y_mm=y, palm_z_mm=z, status="rejected", geometry={})
        result["trials"].append(entry)
        try:
            direction = palm[:3, :3] @ np.array([0., y * .001, z * .001])
            checker.start = live.copy()
            scale = blend(stroke)
            joint_delta = solve_palm_translation(checker, direction, joint_step_max=.012)
            offsets = scale[:, None] * joint_delta
            padded = np.vstack((offsets[:1], offsets, offsets[-1:]))
            velocity = float(np.max(abs(np.diff(padded, axis=0))) / dt)
            accel = float(np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2)
            entry.update(velocity_rad_s=velocity, acceleration_rad_s2=accel)
            if velocity > .09 or accel > .25:
                raise Rejected("wrist unloading exceeds previous motion protection")
            check_live_opening(checker, observed, live, latched, opening, open_end, retreat,
                               entry["geometry"], offsets=offsets)
            entry.update(status="unload_geometry_checked", wrist_joint_delta_rad=joint_delta.tolist())
            result.update(status="wrist_bias_and_retreat_geometry_checked", chosen=len(result["trials"]) - 1,
                          opened_retreat_arm_rad=retreat.tolist(), jaw_targets_m=opening.tolist(),
                          wrist_joint_offsets_rad=offsets.tolist())
            break
        except Rejected as exc:
            entry["reason"] = str(exc)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "planner", "aligned-stations", "receipt"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--receipt-sha256", required=True)
    p.add_argument("--volume-audit", action="store_true")
    p.add_argument("--all-offsets", action="store_true")
    a = p.parse_args()
    if a.all_offsets and not a.volume_audit:
        p.error("the nine-position comparison is only a direct geometry diagnostic")
    root = a.root.resolve(strict=True)
    source = json.loads(checked(a.receipt, a.receipt_sha256))
    trial, = source["trials"]
    reference = trial["active_view"]
    if (trial["case"], trial["slot"], source["aligned_stations_sha256"],
            reference["physical"]["bilateral_run"], reference["release_commands"]) != (
            "GenericRedWineBottle", [4, 1, 1], STATION_SHA, 20, 0):
        p.error("requires only the actual held and grounded wine state")
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", a.out.resolve(),
        "cuda:0", trial["case"], True, "nudge",
        scan=partial(scan, planner=a.planner.resolve(strict=True), published=published, reference=reference,
                         volume_audit=a.volume_audit, all_offsets=a.all_offsets),
        aligned_stations=(a.aligned_stations, STATION_SHA), published_shelf=published, disturbance=lambda *_: None)


if __name__ == "__main__":
    main()
