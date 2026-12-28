"""Try bottle-body recovery from a measured, still-displaced front item."""

import argparse
from functools import partial
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from full_shelf_contact_bump96 import bump, detect_grasp_target, dry_grasp
from full_shelf_recipe_close96 import run_close
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import IMPULSES, PREVIEWS, run, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected


CASE = "SpringWater"
STATIONS_SHA = "4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9"


def tilted_in_front_lane(pose, nominal, depth):
    tilt = float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.))))
    center = (nominal[0] + nominal[1]) / 2.
    deck = nominal[0, 2] + .004
    bottom = pose[:3, 3]
    return (5. <= tilt <= 85. and abs(bottom[0] - center[0]) <= .040
            and nominal[0, 1] - depth <= bottom[1] <= nominal[1, 1]
            and abs(bottom[2] - deck) <= .025), tilt


def staged_pose(initial, vertices, nominal, outward_m=.022):
    pose = initial.copy()
    pose[:3, :3] = Rotation.from_euler("x", -17., degrees=True).as_matrix() @ initial[:3, :3]
    pose[1, 3] -= outward_m
    rotated = vertices @ pose[:3, :3].T
    pose[2, 3] = nominal[0, 2] + .0045 - rotated[:, 2].min()
    return pose


def checked_staged_pose(rigid, frame, initial, vertices, nominal, deck_mesh):
    import mplib
    from dsynth.planning.utils import SapienPlanningWorldV2
    from mplib.collision_detection.fcl import CollisionObject, CollisionRequest, FCLObject, collide
    from sapien.physx import PhysxRigidDynamicComponent, PhysxRigidStaticComponent
    from full_shelf_supported_departure import front_support_margin

    convert = SapienPlanningWorldV2.convert_physx_component
    target = convert(rigid)
    obstacles = []
    for entity in rigid.entity.scene.entities:
        if entity.name == rigid.entity.name or not ("food." in entity.name or "mixed_shelf" in entity.name):
            continue
        if "mixed_shelf" not in entity.name and np.linalg.norm(entity.pose.p - rigid.entity.pose.p) > .5:
            continue
        comp = entity.find_component_by_type(PhysxRigidDynamicComponent)
        if comp is None:
            comp = entity.find_component_by_type(PhysxRigidStaticComponent)
        if comp is not None and (obj := convert(comp)) is not None:
            obstacles.append(obj)
    if target is None or not any("SpringWater:0:1:4:1" in obj.name for obj in obstacles) or not any(
            "mixed_shelf" in obj.name for obj in obstacles):
        raise Rejected("staged geometry requires the real second bottle and deck")

    tested = []
    deck_front = front_support_margin(deck_mesh, nominal[0, 2] + .004,
                                      {"origin_m": initial[:3, 3]})["deck_front_y_m"]
    request = CollisionRequest(num_max_contacts=16, enable_contact=True)
    for depth in (.022, .032, .042, .052, .062):
        proposed = staged_pose(initial, vertices, nominal, depth)
        points = vertices @ proposed[:3, :3].T + proposed[:3, 3]
        lowest = points[points[:, 2] <= points[:, 2].min() + .0015]
        support = lowest[:, 1] >= deck_front + .002
        row = dict(outward_m=depth, inboard_bottom_points=int(support.sum()))
        tested.append(row)
        if not np.any(support):
            row["reason"] = "lowest bottle band has no inboard deck support"
            continue
        transform = frame @ proposed
        q = Rotation.from_matrix(transform[:3, :3]).as_quat()[[3, 0, 1, 2]]
        proxy = FCLObject(target.name, mplib.Pose(p=transform[:3, 3], q=q),
                          [CollisionObject(s.get_collision_geometry()) for s in target.shapes], target.shape_poses)
        touching = [o.name for o in obstacles if collide(proxy, o, request).is_collision()]
        row["overlaps"] = touching
        if not touching:
            return proposed, dict(obstacles_checked=len(obstacles), candidates=tested, deck_front_y_m=deck_front)
    raise Rejected(f"no supported staged start clears frozen shelf and stock: {tested}")


def set_staged_lean(rigid, frame, nominal, tick, *, vertices, deck_mesh, checked=False):
    if tick != 1:
        return None
    from sapien import Pose

    world = np.asarray(rigid.entity.pose.to_transformation_matrix(), dtype=float)
    initial = np.linalg.solve(frame, world)
    if checked:
        proposed, geometry = checked_staged_pose(rigid, frame, initial, vertices, nominal, deck_mesh)
    else:
        proposed, geometry = staged_pose(initial, vertices, nominal), None
    transform = frame @ proposed
    x, y, z, w = Rotation.from_matrix(transform[:3, :3]).as_quat()
    rigid.entity.set_pose(Pose(transform[:3, 3], [w, x, y, z]))
    rigid.set_linear_velocity(np.zeros(3, dtype=np.float32))
    rigid.set_angular_velocity(np.zeros(3, dtype=np.float32))
    return dict(tick=tick, staged_simulation_fixture=True, object_pose_shelf=proposed.tolist(),
                use_for_physical_impact_scoring=False, initial_geometry=geometry)


def recover(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, published,
            staged_fixture=False):
    from full_shelf_supported_departure import front_support_margin

    frame = matrix(shelf)
    change, _, points = detect_grasp_target(before, sensor_views(settled, np.linalg.inv(frame)), nominal, search, model,
                                            connected_depth_refit=True, dense_front_refit=True)
    result = dict(status="front_bottle_not_admitted", observation=change, independent_standing=False,
                  approach_commands=0, closure_commands=0, staged_fixture=staged_fixture)
    fit = change.get("catalog_pose")
    if fit is None or points is None:
        return dict(result, reason="no fresh instance fit")
    pose = visual_matrix(fit)
    admitted, tilt = tilted_in_front_lane(pose, nominal, nominal[1, 1] - nominal[0, 1])
    result["observed_tilt_deg"] = tilt
    if not admitted:
        return dict(result, reason="not a disturbed bottle with its base in the front shelf recovery window")
    deck = published / "scene/shelf_metal_lateral_gap2.glb"
    front = front_support_margin(deck, nominal[0, 2] + .004, fit)
    result["deck_geometry"] = front
    screen = dry_grasp(hold, shelf, target, before, settled, nominal, search, model, out, planner=planner,
                       approach_mode="pad_depth", recenter=True, deck_mesh=deck, reverse_return=True,
                       free_return_yaw=True, connected_depth_refit=True, axis_depth_extent=True,
                       shelf_cell_root=published, staged_insertion=True, dense_front_refit=True)
    result["geometry"] = screen
    details = screen.get("grasp_screen", {})
    recipe = details.get("checked_recipe")
    if staged_fixture or not recipe or screen["status"] != "grasp_and_hover_geometry_checked":
        return dict(result, status=screen["status"])
    candidate = details["candidates"][recipe["candidate_index"]]
    physical = run_close(hold, shelf, target, before, settled, nominal, search, model, out, recipe=recipe,
                         candidate=candidate, planner=planner, slowdown=3, verify_occluded=True,
                         trace_contacts=True, balance_jaw=True, lift_proof=True, connected_refit=True,
                         shelf_cell_root=published, dense_front_refit=True)
    return dict(result, physical=physical, status=physical["status"],
                approach_commands=physical["approach_commands"], closure_commands=physical["closure_commands"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "aligned-stations", "planner", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--pulse-budget-m-s", type=float, choices=(.195, .240, .290), default=.195)
    p.add_argument("--inward-pulse", action="store_true")
    p.add_argument("--staged-lean-fixture", action="store_true")
    p.add_argument("--screen-fixture-overlap", action="store_true")
    args = p.parse_args()
    root = args.root.resolve(strict=True)
    stations = args.aligned_stations.resolve(strict=True)
    if hashlib.sha256(stations.read_bytes()).hexdigest() != STATIONS_SHA:
        p.error("requires the frozen 29 station alignment")
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    if args.screen_fixture_overlap and not args.staged_lean_fixture:
        p.error("initial pose screening applies only to the separate staged fixture")
    direction = "inward" if args.inward_pulse else "front"
    profile = f"spring_{direction}_contact_{round(args.pulse_budget_m_s * 1000):03d}"
    if args.staged_lean_fixture:
        import trimesh

        if args.inward_pulse:
            p.error("a staged pose is a separate diagnostic from a contact impulse")
        asset = root / "shelf_recovery_assets_v01/shelf/scene/bottles/SpringWater.glb"
        vertices = trimesh.load(asset, force="scene").to_mesh().vertices
        profile = "spring_staged_lean17_checked" if args.screen_fixture_overlap else "spring_staged_lean17"
        stimulus = partial(set_staged_lean, vertices=vertices, checked=args.screen_fixture_overlap,
                           deck_mesh=published / "scene/shelf_metal_lateral_gap2.glb")
    else:
        stimulus = partial(bump, speed_budget=args.pulse_budget_m_s, horizontal_direction=(.15, 1. if args.inward_pulse else -1.))
    PREVIEWS.add(CASE)
    IMPULSES[profile] = (0., 0.)
    try:
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", args.out.resolve(),
            "cuda:0", CASE, True, profile, scan=partial(recover, planner=args.planner.resolve(strict=True),
                                                       published=published, staged_fixture=args.staged_lean_fixture),
            published_shelf=published,
            aligned_stations=(stations, STATIONS_SHA), disturbance=stimulus)
    finally:
        PREVIEWS.remove(CASE)
        del IMPULSES[profile]


if __name__ == "__main__":
    main()
