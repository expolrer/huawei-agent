"""Compare upright support on an archived landed pose in fixture-only scenes."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from cola_replan_body_grasp import STATIONS
from cola_support_shape_clone import copy_body
from full_shelf_recovery_probe import checked, matrix
from full_shelf_visual_probe import IMPULSES, run
from shelf_arm_frames import cell_from_verified_shelf
from wine_deck_support29 import footprint


def trial_support(config, timestep, shelf_frame, fixture, stock, landing, floor, front, *, yaw, mode, tilt_y=0.,
                  maximum=80, bottom_gap=.00015):
    import sapien
    from sapien import physx
    import trimesh

    prior = physx.get_scene_config()
    try:
        physx.set_scene_config(config)
        scene = sapien.Scene()
        scene.set_timestep(timestep)
    finally:
        physx.set_scene_config(prior)
    actor, bottle, geometry = copy_body(scene, stock)
    _, _, deck = copy_body(scene, fixture, fixed=True, fixture_mode=mode, frame=shelf_frame, floor=floor)
    chunks = []
    for shape in bottle.collision_shapes:
        vertices = np.asarray(shape.vertices) * np.asarray(shape.scale)
        frame = shape.local_pose.to_transformation_matrix()
        chunks.append(vertices @ frame[:3, :3].T + frame[:3, 3])
    hull = trimesh.points.PointCloud(np.vstack(chunks)).convex_hull
    nominal = landing.copy()
    nominal[:3, :3] = Rotation.from_euler("zy", [yaw, tilt_y], degrees=True).as_matrix() @ nominal[:3, :3]
    if tilt_y:
        nominal[2, 3] += floor + bottom_gap - (hull.vertices @ nominal[2, :3] + nominal[2, 3]).min()
    world = shelf_frame @ nominal
    q = Rotation.from_matrix(world[:3, :3]).as_quat()[[3, 0, 1, 2]]
    actor.set_pose(sapien.Pose(world[:3, 3], q))
    bottle.set_linear_velocity(np.zeros(3, dtype=np.float32))
    bottle.set_angular_velocity(np.zeros(3, dtype=np.float32))
    bottle.wake_up()
    com = np.asarray(bottle.cmass_local_pose.p, dtype=float)[None]
    rows = []
    supported = 0
    for i in range(1, maximum + 1):
        scene.step()
        pose = np.linalg.solve(shelf_frame, actor.pose.to_transformation_matrix())
        contacts = []
        for contact in scene.get_contacts():
            for point in contact.points:
                impulse = float(np.linalg.norm(point.impulse))
                if not np.isfinite(impulse) or impulse <= 1e-5:
                    continue
                at = shelf_frame[:3, :3].T @ (np.asarray(point.position) - shelf_frame[:3, 3])
                contacts.append(dict(shelf_m=at.tolist(), separation_m=float(point.separation), impulse_ns=impulse))
        supported = supported + 1 if contacts else 0
        tilt = float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.))))
        travel = float(np.linalg.norm(pose[:3, 3] - nominal[:3, 3]))
        rows.append(dict(substep=i, tilt_deg=tilt, axis_shelf=pose[:3, 2].tolist(), travel_m=travel,
                         origin_shelf_m=pose[:3, 3].tolist(), contacts=contacts))
        if tilt > 2. or travel > .0012:
            break
    last = rows[-20:]
    last_axes = np.asarray([r["axis_shelf"] for r in last])
    last_origins = np.asarray([r["origin_shelf_m"] for r in last])
    steady = (len(rows) == maximum and supported >= 20
              and np.rad2deg(np.arccos(np.clip(last_axes @ last_axes[-1], -1., 1.))).max() <= .25
              and np.linalg.norm(last_origins - last_origins[-1], axis=1).max() <= .00035)
    return dict(mode=mode, yaw_deg=yaw, initial_lean_y_deg=tilt_y, geometry=[geometry, deck],
                initial_bottom_gap_m=bottom_gap, max_substeps=maximum,
                com_local_m=com[0].tolist(), final_window_quiet=bool(steady),
                initial_footprint=[dict(band_m=band, **footprint(hull, nominal, front, floor, band, com))
                                   for band in (.0006, .001, .0015)],
                final_support_run=supported, rows=rows)


def scan(hold, shelf, target, before, settled, nominal, search, model, out, *, landing, published, lean_controls,
         lean_margin):
    cell = cell_from_verified_shelf(published, nominal)
    frame = matrix(shelf)
    config = hold.env.scene.px.get_config()
    dt = float(hold.env.scene.timestep)
    if lean_margin:
        settings = [("whole", 0., tilt, gap, 240) for tilt in (.20, .25, .30) for gap in (.00005, .00015, .00025)]
    elif lean_controls:
        settings = [("whole", 0., tilt, .00015, 80) for tilt in (-1., -.5, -.25, 0., .25, .5, 1.)]
    else:
        settings = [("whole", 0., 0., .00015, 80), ("deck_only", 0., 0., .00015, 80),
                    ("whole", 90., 0., .00015, 80), ("whole", -90., 0., .00015, 80)]
    cases = [trial_support(config, dt, frame, shelf._objs[0], target._objs[0], landing, cell.floor, cell.front,
                           yaw=yaw, mode=mode, tilt_y=tilt, maximum=maximum, bottom_gap=gap)
             for mode, yaw, tilt, gap, maximum in settings]
    return dict(status="upright_support_controls_checked", arm_commands=0, scene_clones=cases,
                sim_only=True, calibrated_floor_m=cell.floor)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "aligned-stations", "fixture-receipt", "landing-receipt"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--fixture-sha256", required=True)
    p.add_argument("--landing-sha256", required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--lean-controls", action="store_true")
    modes.add_argument("--lean-margin", action="store_true")
    a = p.parse_args()
    fixture = json.loads(checked(a.fixture_receipt, a.fixture_sha256))
    landing_source = json.loads(checked(a.landing_receipt, a.landing_sha256))
    trial, = fixture["trials"]
    ground, = landing_source["trials"]
    if (trial["case"], trial["slot"], fixture["aligned_stations_sha256"], trial["active_view"]["fixture_aisle_offset_m"]) != (
            "cola", [2, 1, 1], STATIONS["96"], .008):
        p.error("requires the same 96 upright support stop")
    if (ground["case"], ground["slot"]) != ("cola", [2, 1, 1]):
        p.error("requires the paired landing report")
    landing = np.array(ground["active_view"]["landing"]["attempts"][0]["landing_pose_shelf"])
    landing[1, 3] -= trial["active_view"]["fixture_aisle_offset_m"]
    root = a.root.resolve(strict=True)
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    profile = "cola_upright_support_isolation"
    IMPULSES[profile] = (0., 0.)
    try:
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
            a.out.resolve(), "cuda:0", "cola", True, profile,
            scan=partial(scan, landing=landing, published=published, lean_controls=a.lean_controls,
                         lean_margin=a.lean_margin),
            aligned_stations=(a.aligned_stations, STATIONS["96"]), published_shelf=published,
            disturbance=lambda *_: None)
    finally:
        del IMPULSES[profile]


if __name__ == "__main__":
    main()
