"""Screen a can righting path supported by the calibrated shelf; do not move the arm."""

import argparse
from functools import partial
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from full_shelf_contact_bump96 import bump, detect_grasp_target
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import IMPULSES, run, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck


def supported_poses(pose, surface, deck_z, sign, *, rolling_contact=False, shift_x_m=0., near_upright=False,
                    max_step_deg=1., shallow_geometry=False):
    up = np.array([0., 0., 1.])
    axis = pose[:3, 2] * sign
    normal = np.cross(axis, up)
    angle = np.arctan2(np.linalg.norm(normal), axis @ up)
    if shallow_geometry and (near_upright or sign != 1 or not rolling_contact or shift_x_m != 0.):
        raise ValueError("shallow diagnostic must use the observed base and rolling deck support")
    lo, hi = (2., 6.) if shallow_geometry else (8., 25.) if near_upright else (30., 150.)
    if not np.deg2rad(lo) < angle < np.deg2rad(hi):
        raise Rejected("target axis is outside the deck-roll diagnosis window")
    if not .1 <= max_step_deg <= 1.:
        raise ValueError("support roll step must stay within 0.1 to 1 degree")
    normal /= np.linalg.norm(normal)
    points = surface @ pose[:3, :3].T + pose[:3, 3]
    end = surface[:, 2].min() if sign > 0 else surface[:, 2].max()
    rim = points[np.isclose(surface[:, 2], end, atol=1e-8, rtol=0.)]
    anchor = rim[np.argmin(rim[:, 2])].copy()
    offset = deck_z - points[:, 2].min()
    if abs(offset) > .003:
        raise Rejected("observed can is more than three millimeters from calibrated deck support")
    if not np.isfinite(shift_x_m) or abs(shift_x_m) > .006:
        raise Rejected("pre-roll deck slide exceeds six millimeters")
    if shift_x_m:
        for dx in np.linspace(0., shift_x_m, 1 + int(np.ceil(abs(shift_x_m) / .0005))):
            translated = pose.copy()
            translated[0, 3] += dx
            support = points[points[:, 2] <= points[:, 2].min() + .001, :2] + [dx, 0.]
            yield translated, support
        pose = translated
        points[:, 0] += shift_x_m
        anchor[0] += shift_x_m
    previous = pose.copy()
    previous_surface = points
    previous_angle = 0.
    for radians in np.linspace(0., angle, 1 + int(np.ceil(np.rad2deg(angle) / max_step_deg))):
        if rolling_contact:
            source, source_surface, step_angle = previous, previous_surface, radians - previous_angle
        else:
            source, source_surface, step_angle = pose, points, radians
        turn = Rotation.from_rotvec(normal * step_angle).as_matrix()
        current_anchor = anchor
        if rolling_contact:
            # A horizontal rim or side can have multiple co-support points.
            heights = source_surface[:, 2]
            contacts = source_surface[heights <= heights.min() + .00005]
            next_low = (source_surface @ turn[2]).min()
            next_heights = next_low + contacts[:, 2] - contacts @ turn[2]
            current_anchor = contacts[np.argmin(abs(next_heights - points[:, 2].min()))]
        sample = source.copy()
        sample[:3, :3] = turn @ source[:3, :3]
        sample[:3, 3] = current_anchor + turn @ (source[:3, 3] - current_anchor)
        surface_now = (source_surface - current_anchor) @ turn.T + current_anchor
        correction = points[:, 2].min() - surface_now[:, 2].min()
        if abs(correction) > (.0005 if rolling_contact else .003):
            raise Rejected("roll would require losing deck support or penetrating it")
        sample[2, 3] += correction
        surface_now[:, 2] += correction
        support = surface_now[surface_now[:, 2] <= surface_now[:, 2].min() + .001]
        yield sample, support[:, :2]
        previous, previous_surface, previous_angle = sample, surface_now, radians


def deck_bounds(mesh_file, z):
    import trimesh

    mesh = trimesh.load(mesh_file, force="scene").to_mesh()
    patches = ((np.abs(mesh.triangles.mean(axis=1)[:, 2] - z) < .003)
               & (mesh.face_normals[:, 2] > .99) & (mesh.area_faces > .10))
    if patches.sum() < 2:
        raise Rejected("could not resolve the calibrated shelf support plane")
    low = mesh.triangles[patches, :, :2].min(axis=(0, 1))
    high = mesh.triangles[patches, :, :2].max(axis=(0, 1))
    if not np.isclose(mesh.area_faces[patches].sum(), np.prod(high - low), rtol=.005):
        raise Rejected("calibrated shelf support plane does not cover a rectangle")
    return low, high


def screen(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, deck_mesh, rolling_contact):
    frame = matrix(shelf)
    observed, _, _ = detect_grasp_target(before, sensor_views(settled, np.linalg.inv(frame)), nominal, search, model)
    result = dict(status="no_deck_roll_admitted", observation=observed, checks=[], arm_commands=0, closure_commands=0)
    if observed.get("catalog_pose") is None:
        return result
    scene = SharedExitCheck(hold.env, target, frame, planner).scene
    deck_z = float(nominal[0, 2] + .004)
    low, high = deck_bounds(deck_mesh, deck_z)
    pose = visual_matrix(observed["catalog_pose"])
    surface = model.support_points(144)
    inward = np.sign(nominal[:, 0].mean() - (pose[0, 3] + .5 * model.z[-1] * pose[0, 2]))
    shifts = (0., inward * .003, inward * .006) if rolling_contact else (0.,)
    for sign, slide in product((1, -1), shifts):
        row = dict(direction=sign, slide_x_m=slide, hypotheses=[])
        result["checks"].append(row)
        nominal_path = []
        for shift in (0., -.001, .001):
            variant = pose.copy()
            variant[0, 3] += shift
            trial = dict(shift_m=shift, checked_samples=0)
            row["hypotheses"].append(trial)
            try:
                for sample, support in supported_poses(variant, surface, deck_z, sign, rolling_contact=rolling_contact,
                                                       shift_x_m=slide):
                    if np.any(support < low + .002) or np.any(support > high - .002):
                        raise Rejected("predicted support runs off the calibrated deck")
                    hits = scene.contacts(sample)
                    if any("mixed_shelf" not in c["obstacle"] or c["depth_m"] is None or c["depth_m"] > .003
                           for c in hits):
                        trial["conflicts"] = hits
                        raise Rejected("predicted new stock or fixture contact")
                    trial["checked_samples"] += 1
                    if shift == 0.:
                        nominal_path.append(sample.tolist())
            except Rejected as exc:
                trial["reason"] = str(exc)
            else:
                center = sample[:3, 3] + .5 * model.z[-1] * sample[:3, 2]
                trial["final_xy_error_m"] = (center[:2] - nominal[:, :2].mean(axis=0)).tolist()
        if all("final_xy_error_m" in trial for trial in row["hypotheses"]):
            result["status"] = "deck_roll_payload_geometry_checked"
            row["nominal_payload_path_shelf"] = nominal_path
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--rolling-contact", action="store_true")
    a = p.parse_args()
    root, stations = a.root.resolve(strict=True), a.aligned_stations.resolve(strict=True)
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    profile = "cherry_pivot_threshold"
    IMPULSES[profile] = 0., 0.
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "CherrySodaCan", True, selected_impulse=profile,
        scan=partial(screen, planner=root / "recovery_full_shelf.Je35cnRJ/frozen_fixture/frame_consistent_planner.py",
                     deck_mesh=shelf / "scene/shelf_metal_lateral_gap2.glb", rolling_contact=a.rolling_contact),
        published_shelf=shelf, aligned_stations=(stations, hashlib.sha256(stations.read_bytes()).hexdigest()),
        disturbance=partial(bump, speed_budget=None))
