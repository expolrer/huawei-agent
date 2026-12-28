"""Audit the initial wine-bottle palm contact before trying a supported grasp."""

import argparse
from functools import partial
import hashlib
from pathlib import Path

import numpy as np

from cherry_contact_audit29 import pair_gap
from full_shelf_active_view import entity_names
from full_shelf_recovery_probe import matrix
from full_shelf_supported_grasp import screen_supported_transfer
from full_shelf_visual_probe import detect, run, sensor_views
from payload_geometry import visual_matrix
from shared_exit import SharedExitCheck


ALIGNMENT_SHA256 = "4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9"


def axial_witness(position_shelf, catalog_pose):
    position = np.asarray(position_shelf, dtype=float)
    axis = catalog_pose[:3, 2]
    relative = position - catalog_pose[:3, 3]
    height = float(relative @ axis)
    return dict(shelf_m=position.tolist(), axial_height_m=height,
                radial_distance_m=float(np.linalg.norm(relative - height * axis)))


def physical_palm_contact(env, target, shelf_from_world, visual):
    names = entity_names(target)
    pairs = []
    bodies = {}
    for contact in env.scene.get_contacts():
        by_name = {getattr(body, "entity", body).name: body for body in contact.bodies}
        hits = by_name.keys() & names
        if len(hits) != 1 or "gripper_link" not in by_name:
            continue
        name, = hits
        bodies = dict(palm=by_name["gripper_link"], bottle=by_name[name])
        for point in contact.points:
            p = np.asarray(point.position)
            impulse = float(np.linalg.norm(point.impulse))
            separation = float(point.separation)
            if impulse > 1e-5 and np.isfinite(p).all() and np.isfinite(separation):
                slot = shelf_from_world[:3, :3] @ p + shelf_from_world[:3, 3]
                pairs.append(dict(axial_witness(slot, visual), impulse_ns=impulse, separation_m=separation))
    return bodies, pairs


def compare_palm_shapes(checker, bodies, visual):
    from dsynth.planning.utils import SapienPlanningWorldV2
    from mplib.collision_detection.fcl import CollisionObject, FCLObject

    def at_pose(obj, pose):
        return FCLObject(obj.name, pose, [CollisionObject(s.get_collision_geometry()) for s in obj.shapes],
                         obj.shape_poses)

    checker.place(visual, checker.start)
    links = {obj.name: obj for obj in checker.pp.robot.get_fcl_model().get_collision_objects()}
    palm = links["gripper_link"]
    bottle = checker.world.get_object(checker.label)
    frame = np.linalg.inv(palm.pose.to_transformation_matrix())
    results = {"planning_shapes_at_rgbd_pose": pair_gap(palm, bottle, frame)}
    if not bodies:
        return results
    actual = {key: SapienPlanningWorldV2.convert_physx_component(value) for key, value in bodies.items()}
    if any(obj is None for obj in actual.values()):
        return dict(results, note="physics collision hulls unavailable for comparison")
    world_to_plan = checker.planner.world_from_plan.inv()
    physical_palm = at_pose(actual["palm"], world_to_plan * actual["palm"].pose)
    physical_bottle = at_pose(actual["bottle"], world_to_plan * actual["bottle"].pose)
    pal = at_pose(actual["palm"], palm.pose)
    bot = at_pose(actual["bottle"], bottle.pose)
    offsets = {key: [dict(contact_m=float(s.contact_offset), rest_m=float(s.rest_offset),
                          kind=type(s).__name__) for s in body.collision_shapes]
               for key, body in bodies.items()}
    results.update(physics_palm_at_robot_fk=pair_gap(pal, bottle, frame),
                   physics_bottle_at_rgbd_pose=pair_gap(palm, bot, frame),
                   physics_shapes_at_rgbd_pose=pair_gap(pal, bot, frame),
                   physics_shapes_at_actor_pose_audit=pair_gap(physical_palm, physical_bottle, frame),
                   physics_shape_offsets=offsets)
    return results


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, tipped_axis_stage=False):
    frame = matrix(shelf)
    shelf_from_world = np.linalg.inv(frame)
    change, _, _ = detect(before, sensor_views(settled, shelf_from_world), nominal, search, model)
    result = dict(status="initial_support_pose_unverified", observation=change, arm_commands=0,
                  closure_commands=0, independent_standing=False)
    if "catalog_pose" not in change:
        return result
    fit = change["catalog_pose"]
    visual = visual_matrix(fit)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    bodies, points = physical_palm_contact(hold.env, target, shelf_from_world, visual)
    result.update(status="initial_support_audited", physical_palm_contacts=points,
                  collision_comparison=compare_palm_shapes(checker, bodies, visual),
                  actor_transform_only_used_for_diagnostic=True)
    # The plan still uses recognized depth and the unchanged palm and neighbor gates.
    result["supported_grasp_screen"] = screen_supported_transfer(
        hold, shelf, target, fit, model, planner, optical_roll=True, bidirectional_relief=True,
        contact_centered=True, endpoint_first=True, jaw_center_search=True, compound_wrist=True,
        dense_jaw_sweep=True, progress_file=out / "initial_palm_candidates.jsonl", tipped_axis_stage=tipped_axis_stage,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tipped-axis-stage", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    stations = args.aligned_stations.resolve(strict=True)
    if hashlib.sha256(stations.read_bytes()).hexdigest() != ALIGNMENT_SHA256:
        parser.error("29 station calibration differs from the frozen shelf")
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        args.out.resolve(), "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(probe, planner=args.planner.resolve(strict=True), tipped_axis_stage=args.tipped_axis_stage),
        published_shelf=root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work",
        aligned_stations=(stations, ALIGNMENT_SHA256))
