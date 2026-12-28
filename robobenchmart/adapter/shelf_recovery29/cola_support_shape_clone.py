"""Isolate original fixture geometry in independent CPU contact scenes."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import sapien
from sapien import physx

from cola_near_contact_audit96 import pair_points
from cola_replan_body_grasp import STATIONS
from cola_support_wrench_audit import FRONT_SUFFIX, summarize
from full_shelf_contact_bump96 import OUTER_EDGE_DIRECTION, bump
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import IMPULSES, run
from shelf_arm_frames import cell_from_verified_shelf


def canonical_vertices(vertices):
    return np.array(sorted(np.round(np.asarray(vertices, dtype=float), 6).tolist()))


def canonical_faces(vertices, triangles):
    vertices = np.round(np.asarray(vertices, dtype=float), 6)
    rows = []
    for face in vertices[np.asarray(triangles)]:
        triple = [tuple(x) for x in face]
        # A cyclic change preserves the orientation; swapping vertices does not.
        rows.append(min(tuple(triple[i:] + triple[:i]) for i in range(3)))
    return sorted(rows)


def copy_shape(shape, faces=None, *, mesh_source=None):
    kind = type(shape)
    material = shape.physical_material
    if kind is physx.PhysxCollisionShapeBox:
        copy = kind(shape.half_size, material)
    elif kind is physx.PhysxCollisionShapeConvexMesh:
        source = shape.vertices if mesh_source is None else str(mesh_source)
        copy = kind(source, shape.scale, material)
        if not np.array_equal(canonical_vertices(copy.vertices), canonical_vertices(shape.vertices)):
            raise ValueError("recooked convex mesh changed its vertices")
    elif kind is physx.PhysxCollisionShapeTriangleMesh:
        faces = shape.triangles if faces is None else faces
        copy = kind(shape.vertices, faces, shape.scale, material)
        if canonical_faces(copy.vertices, copy.triangles) != canonical_faces(shape.vertices, faces):
            raise ValueError(f"recooked triangle mesh changed its oriented faces: "
                             f"{len(shape.vertices)}/{len(faces)} to {len(copy.vertices)}/{len(copy.triangles)}")
    else:
        raise ValueError(f"unsupported original shape type: {kind.__name__}")
    copy.set_local_pose(shape.local_pose)
    copy.set_collision_groups(shape.collision_groups)
    copy.set_contact_offset(shape.contact_offset)
    copy.set_rest_offset(shape.rest_offset)
    copy.set_density(shape.density)
    copy.set_patch_radius(shape.patch_radius)
    copy.set_min_patch_radius(shape.min_patch_radius)
    if (copy.collision_groups != shape.collision_groups or copy.contact_offset != shape.contact_offset
            or copy.rest_offset != shape.rest_offset):
        raise ValueError("copied shape configuration differs")
    return copy


def deck_faces(vertices_shelf, faces, floor):
    coords = np.asarray(vertices_shelf, dtype=float)[faces]
    edges = coords[:, 1:3] - coords[:, :1]
    normal = np.cross(edges[:, 0], edges[:, 1])
    length = np.linalg.norm(normal, axis=1)
    return ((np.max(np.abs(coords[:, :, 2] - floor), axis=1) < .0005)
            & (length > 1e-9) & (np.abs(normal[:, 2]) >= .995 * length))


def copy_body(scene, entity, *, fixed=False, fixture_mode="whole", frame=None, floor=None):
    dynamic = entity.find_component_by_type(physx.PhysxRigidDynamicComponent)
    original = dynamic if dynamic is not None else entity.find_component_by_type(physx.PhysxRigidStaticComponent)
    if original is None or (fixed and dynamic is not None and not dynamic.kinematic):
        raise ValueError(f"expected an available stationary fixture or dynamic stock body: {entity.name}")
    out = sapien.Entity()
    out.name = entity.name
    out.set_pose(entity.pose)
    duplicate = (physx.PhysxRigidDynamicComponent() if dynamic is not None and not fixed
                 else physx.PhysxRigidStaticComponent())
    groups = []
    for shape in original.collision_shapes:
        if not fixed or fixture_mode == "whole":
            duplicate.attach(copy_shape(shape))
            continue
        if type(shape) is not physx.PhysxCollisionShapeTriangleMesh:
            raise ValueError("deck split requires the original triangle-mesh fixture")
        shelf_from_geometry = np.linalg.solve(
            frame, entity.pose.to_transformation_matrix() @ shape.local_pose.to_transformation_matrix())
        local = np.asarray(shape.vertices) * np.asarray(shape.scale)
        vertices = local @ shelf_from_geometry[:3, :3].T + shelf_from_geometry[:3, 3]
        faces = np.asarray(shape.triangles)
        mask = deck_faces(vertices, faces, floor)
        if not mask.any() or mask.all():
            raise ValueError("original mesh does not contain a distinct horizontal deck")
        duplicate.attach(copy_shape(shape, faces[mask]))
        if fixture_mode == "split":
            duplicate.attach(copy_shape(shape, faces[~mask]))
        groups.append(dict(deck_faces=int(mask.sum()), other_faces=int((~mask).sum()),
                           other_faces_retained=fixture_mode == "split"))
    out.add_component(duplicate)
    scene.add_entity(out)
    if dynamic is not None and not fixed:
        duplicate.set_mass(dynamic.mass)
        duplicate.set_inertia(dynamic.inertia)
        duplicate.set_cmass_local_pose(dynamic.cmass_local_pose)
        duplicate.set_linear_damping(dynamic.linear_damping)
        duplicate.set_angular_damping(dynamic.angular_damping)
        duplicate.set_disable_gravity(dynamic.disable_gravity)
        duplicate.set_solver_position_iterations(dynamic.get_solver_position_iterations())
        duplicate.set_solver_velocity_iterations(dynamic.get_solver_velocity_iterations())
        duplicate.set_sleep_threshold(dynamic.sleep_threshold)
        duplicate.set_linear_velocity(dynamic.linear_velocity)
        duplicate.set_angular_velocity(dynamic.angular_velocity)
        if dynamic.is_sleeping() if callable(dynamic.is_sleeping) else dynamic.is_sleeping:
            duplicate.put_to_sleep()
        if (abs(duplicate.mass - dynamic.mass) > 1e-7 or not np.allclose(duplicate.inertia, dynamic.inertia)
                or not np.allclose(duplicate.cmass_local_pose.to_transformation_matrix(),
                                   dynamic.cmass_local_pose.to_transformation_matrix())):
            raise ValueError("copied rigid body mass properties differ")
    digest = dict(entity=entity.name, original_dynamic=dynamic is not None,
                  shape_types=[type(s).__name__ for s in duplicate.collision_shapes], fixture_face_groups=groups,
                  original_pose=entity.pose.to_transformation_matrix().tolist())
    return out, duplicate, digest


def compare_idle_support(env, shelf, target, nominal):
    """Compare reported point impulses at identical initial conditions, without moving the arm."""
    config = env.scene.px.get_config()
    frame = matrix(shelf)
    dt = 1./env.sim_freq
    result = {}
    for mode in ("whole","split"):
        default = physx.get_scene_config()
        try:
            physx.set_scene_config(config)
            scene = sapien.Scene()
            scene.set_timestep(dt)
        finally:
            physx.set_scene_config(default)
        bottle, body, _ = copy_body(scene,target._objs[0])
        deck, _, geometry = copy_body(scene,shelf._objs[0],fixed=True,fixture_mode=mode,
                                      frame=frame,floor=float(nominal[0,2]+.004))
        body.wake_up()
        samples = []
        for _ in range(40):
            start = float(body.linear_velocity[2])
            scene.step()
            impulses = []
            for contact in scene.get_contacts():
                names = [b.entity.name for b in contact.bodies]
                if set(names)!={bottle.name,deck.name}:
                    raise ValueError("unidentified contact in isolated support probe")
                sign = 1 if names[0]==bottle.name else -1
                impulses.extend(sign*np.asarray(pt.impulse,dtype=float) for pt in contact.points)
            vz = float(body.linear_velocity[2])
            expected = body.mass*((vz-start)/dt-config.gravity[2])
            samples.append(dict(pose=bottle.pose.to_transformation_matrix().tolist(),
                                expected_n=expected,vertical_n=sum(x[2] for x in impulses)/dt,
                                peak_ns=max((np.linalg.norm(x) for x in impulses),default=0.)))
        result[mode] = dict(geometry=geometry,rows=samples)
    return result


def install_pad_clones(hold,scene,checker,world_from_plan,start,report):
    fk = checker.pp.pinocchio_model
    def transform(index):
        return world_from_plan @ fk.get_link_pose(index).to_transformation_matrix()
    fk.compute_forward_kinematics(start)
    pads = {}
    for side in ("l","r"):
        name = side+"_gripper_finger_link"
        link, = [x for x in hold.robot.get_links() if x.name==name]
        index = fk.get_link_names().index(name)
        entity = sapien.Entity()
        entity.name = "fk_proxy_"+name
        entity.set_pose(sapien.Pose(transform(index).astype(np.float32)))
        body = physx.PhysxRigidDynamicComponent()
        body.set_kinematic(True)
        assets = next(parent/"shelf_recovery_assets_v01" for parent in Path(__file__).resolve().parents
                      if (parent/"shelf_recovery_assets_v01").is_dir())
        mesh = assets/"RoboBenchMart/dsynth/assets/urdf/fetch/fetch_description/meshes"/(name+".STL")
        for shape in link._objs[0].collision_shapes:
            body.attach(copy_shape(shape,mesh_source=mesh))
        report.setdefault("pad_sha256",{})[name] = hashlib.sha256(mesh.read_bytes()).hexdigest()
        if not body.collision_shapes:
            raise Rejected("empty pad proxy")
        entity.add_component(body)
        scene.add_entity(entity)
        pads[entity.name] = (index,body)
    return pads,fk,transform


def pivot_clone(hold,shelf,target,checker,route,report,*,reverse=False,withdraw=None):
    """Isolated full-stock dynamics with FK-driven pad shapes, not an arm acceptance run."""
    from recovery import Rejected
    env = hold.env
    hz = float(env.sim_freq)
    substeps = int(round(hz*env.control_timestep))
    if hz!=100 or substeps!=5 or len(env.actors["products"])!=108:
        raise Rejected("unexpected pivot fixture")
    # Dedicated, terminal diagnostic: never recook the stock or advance a production run.
    scene, = env.scene.sub_scenes
    if abs(scene.get_timestep()-1./hz)>1e-8:
        raise Rejected("unexpected native timestep")
    report["fixture"] = "native_full_shelf_terminal_probe"
    frame = matrix(shelf)
    inv = np.linalg.inv(frame)
    world_from_plan = frame @ np.linalg.inv(checker.scene.plan_from_slot)
    deck, = shelf._objs
    bottle, = target._objs
    others = {}
    for actor in env.actors["products"].values():
        if actor._objs[0].name!=bottle.name:
            obj, = actor._objs
            others[obj.name] = (obj,obj.pose.p.copy())
    if len(others)!=107:
        raise Rejected("incomplete isolated stock")
    pads,fk,transform=install_pad_clones(hold,scene,checker,world_from_plan,route[0],report)
    report.update(status="isolated_screen_stopped",commands=len(route)-1,samples=[],peak_n=0.,
                  peak_neighbor_m=0.,peak_tilt_deg=0.)
    home = inv @ bottle.pose.to_transformation_matrix()
    active = "r_gripper_finger_link" if reverse else "l_gripper_finger_link"
    history=None
    if report.get("audit_pad_geometry"):
        from bottle_base_probe import points
        stock=bottle.find_component_by_type(physx.PhysxRigidDynamicComponent)
        history=report["pad_geometry"]=dict(
            target=[points(s).tolist() for s in stock.collision_shapes],
            pads={key:[points(s).tolist() for s in body.collision_shapes]
                  for key,(_,body) in pads.items()},ticks=[],motion_authorized=False)
    def friction(shapes):
        return sorted(set((float(s.physical_material.static_friction),float(s.physical_material.dynamic_friction))
                          for s in shapes))
    report["friction_static_dynamic"]=dict(
        deck=friction(deck.find_component_by_type(physx.PhysxRigidStaticComponent).collision_shapes)
        if deck.find_component_by_type(physx.PhysxRigidStaticComponent) is not None else None,
        target=friction(bottle.find_component_by_type(physx.PhysxRigidDynamicComponent).collision_shapes),
        pad=friction(pads["fk_proxy_"+active][1].collision_shapes))
    def step(q):
        fk.compute_forward_kinematics(q)
        for index,body in pads.values():
            body.set_kinematic_target(sapien.Pose(transform(index).astype(np.float32)))
        scene.step()
        physical = inv @ bottle.pose.to_transformation_matrix()
        if history is not None:
            history["ticks"].append(dict(target=physical.tolist(),phase=report["phase"],
                pads={key:(inv@body.entity.pose.to_transformation_matrix()).tolist()
                      for key,(_,body) in pads.items()}))
        checker.place(physical,q)
        for hit in checker.world.check_collision():
            if {hit.link_name1,hit.link_name2}!={active,checker.label}:
                if (report.get("phase")=="return" and not reverse and report.get("first_contact_height_m")
                        and {hit.link_name1,hit.link_name2}=={"r_gripper_finger_link",checker.label}):
                    from mplib.collision_detection.fcl import CollisionRequest
                    from short_bottle_upright_push import read_side_touch
                    stop=report["opposite_stop"]=dict(motion_authorized=False,
                        tick=len(report["samples"])+1,arm_rad=q[checker.indices].tolist(),
                        pose_audit_only=physical.tolist(),tilt_deg=float(np.degrees(
                            np.arccos(np.clip(physical[2,2],-1.,1.)))))
                    axis=physical[:3,2]
                    inward=np.array([-1.,-.08,0.])
                    inward-=axis*(axis@inward)
                    if np.linalg.norm(inward)>1e-6:
                        stop["contact"]=read_side_touch(checker,physical,q,"r_gripper_finger_link",
                            inward/np.linalg.norm(inward),np.mean(report["first_contact_height_m"]),
                            CollisionRequest(num_max_contacts=16,enable_contact=True))
                raise Rejected("arm collision: "+str((hit.link_name1,hit.link_name2)))
        force = np.zeros(3)
        for c in scene.get_contacts():
            names = [b.entity.name for b in c.bodies]
            if not (set(names)&pads.keys() or bottle.name in names):
                continue
            impulse = sum((np.asarray(p.impulse,dtype=float) for p in c.points),np.zeros(3))
            if not np.isfinite(impulse).all():
                raise Rejected("invalid clone impulse")
            if set(names)=={bottle.name,"fk_proxy_"+active}:
                force += impulse*hz*(1 if names[0]==bottle.name else -1)
                if np.linalg.norm(impulse)>0 and "first_contact_height_m" not in report:
                    report["first_contact_height_m"]=[float((inv@np.r_[p.position,1.])[2]-home[2,3])
                                                      for p in c.points]
            elif set(names)!={bottle.name,deck.name} and any(
                    not np.isfinite(p.separation) or p.separation<=0 or np.any(np.asarray(p.impulse)!=0)
                    for p in c.points):
                report["unexpected_pair"]=names
                raise Rejected("unexpected clone contact: "+str(names))
        tilt = float(np.rad2deg(np.arccos(np.clip(physical[2,2],-1.,1.))))
        load = float(np.linalg.norm(force))
        peak = max(float(np.linalg.norm(obj.pose.p-x)) for obj,x in others.values())
        report["peak_n"] = max(report["peak_n"],load)
        report["peak_neighbor_m"] = max(report["peak_neighbor_m"],peak)
        report["peak_tilt_deg"] = max(report["peak_tilt_deg"],tilt)
        report["samples"].append(dict(tilt_deg=tilt,force_n=load,delta_m=(physical[:3,3]-home[:3,3]).tolist()))
        if load>50 or peak>.0015 or physical[2,3]<home[2,3]-.005:
            raise Rejected("isolated force, neighbor or shelf limit")
    try:
        back=route[::-1] if withdraw is None else np.asarray(withdraw)
        if (back.ndim!=2 or len(back)<2 or not np.isfinite(back).all()
                or not np.array_equal(back[0],route[-1])):
            raise Rejected("discontinuous simulated pad withdrawal")
        report["withdraw_commands"]=len(back)-1
        for label,path in (("advance",route),("return",back)):
            report["phase"] = label
            for a,b in zip(path,path[1:]):
                for q in np.linspace(a,b,substeps+1)[1:]:
                    step(q)
        report["phase"] = "settle"
        settled_xy = []
        for _ in range(100):
            step(back[-1])
            settled_xy.append((inv @ bottle.pose.to_transformation_matrix())[:2,3])
        if reverse and "slot_bounds_m" in report:
            bounds = np.asarray(report["slot_bounds_m"])
            xy = np.asarray(settled_xy)
            margin = np.minimum(xy-bounds[:,0],bounds[:,1]-xy)
            report["settle_audit"] = dict(final_xy_m=xy[-1].tolist(),min_margin_m=margin.min(axis=0).tolist(),
                                          in_zone_ticks=int(np.all(margin>=0,axis=1).sum()))
        report["status"] = "isolated_cycle_observed"
    finally:
        for _,body in pads.values():
            scene.remove_entity(body.entity)


def fingerprint(row):
    force = np.asarray(row["resultant_reported_shelf_force_n"], dtype=float)
    expected = np.asarray(row["expected_shelf_force_n"], dtype=float)
    return float(np.linalg.norm(force - expected))


def clone_case(config, dt, frame, fixture, target, additional, out, label, *, fixture_mode="whole", floor=None):
    default = physx.get_scene_config()
    try:
        physx.set_scene_config(config)
        scene = sapien.Scene()
        scene.set_timestep(dt)
    finally:
        physx.set_scene_config(default)
    clone, rigid, info = copy_body(scene, target)
    geometry = [info]
    for source in (fixture, *additional):
        _, _, info = copy_body(scene, source, fixed=source is fixture, fixture_mode=fixture_mode, frame=frame, floor=floor)
        geometry.append(info)
    origin = np.asarray(clone.pose.p, dtype=float)
    start_velocity = np.asarray(rigid.linear_velocity, dtype=float)
    rows = []
    rigid.wake_up()
    for _ in range(40):
        scene.step()
        rows.append(dict(shelf_world=frame.tolist(),
                         actors_shelf={"front": np.linalg.solve(frame, clone.pose.to_transformation_matrix()).tolist()},
                         contacts=[p for c in scene.get_contacts()
                                   if (p := pair_points(c, {clone.name}, set(), set()))]))
        if np.linalg.norm(np.asarray(clone.pose.p) - origin) > .01:
            break
    summary = summarize(rows, dt)
    total = sum((np.array(item["mean_force_shelf_n"]) for item in summary.values()), np.zeros(3))
    gravity = np.zeros(3) if rigid.disable_gravity else np.asarray(config.gravity, dtype=float)
    dv = np.asarray(rigid.linear_velocity, dtype=float) - start_velocity
    expected = float(rigid.mass) * (frame[:3, :3].T @ (dv / (dt * len(rows)) - gravity))
    report = dict(case=label, geometry=geometry, contact_summary=summary, substeps=len(rows),
                  target_travel_m=float(np.linalg.norm(np.asarray(clone.pose.p) - origin)),
                  resultant_reported_shelf_force_n=total.tolist(), expected_shelf_force_n=expected.tolist())
    report["force_residual_n"] = fingerprint(report)
    (out / f"clone_{label}_samples.json").write_text(json.dumps(rows, allow_nan=False) + "\n", encoding="utf-8")
    return report


def inspect(hold, shelf, target, before, settled, nominal, search, model, out, *, neighbors, fixture_mode, published):
    env = hold.env
    config = env.scene.px.get_config()
    frame = matrix(shelf)
    origin = target._objs[0]
    if not origin.name.endswith(FRONT_SUFFIX) or len(target._objs) != 1 or len(shelf._objs) != 1:
        raise ValueError("expected one original front bottle and one original shelf body")
    same_column = []
    if neighbors:
        key = next(n for n, a in env.actors["products"].items() if a is target)
        for i in (1, 2):
            neighbor = env.actors["products"][key[:-1] + str(i)]
            if len(neighbor._objs) != 1:
                raise ValueError("expected one body per same-column item")
            same_column.append(neighbor._objs[0])
    cases = [clone_case(config, 1. / env.sim_freq, frame, shelf._objs[0], origin, [], out, "pair")]
    if neighbors:
        cases.append(clone_case(config, 1. / env.sim_freq, frame, shelf._objs[0], origin, same_column, out, "column"))
    if fixture_mode != "whole":
        cell = cell_from_verified_shelf(published, nominal)
        cases.append(clone_case(config, 1. / env.sim_freq, frame, shelf._objs[0], origin, [], out, fixture_mode,
                                fixture_mode=fixture_mode, floor=cell.floor))
    return dict(status="independent_support_cases_checked", arm_commands=0, closure_commands=0, cases=cases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--host", choices=STATIONS, required=True)
    p.add_argument("--add-column", action="store_true")
    p.add_argument("--fixture-control", choices=("whole", "deck_only", "split"), default="whole")
    a = p.parse_args()
    station = a.aligned_stations.resolve(strict=True)
    digest = STATIONS[a.host]
    if hashlib.sha256(station.read_bytes()).hexdigest() != digest:
        p.error("aligned station differs")
    root = a.root.resolve(strict=True)
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    profile = "cola_outer_edge"
    IMPULSES[profile] = (0., 0.)
    try:
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", a.out.resolve(),
            "cuda:0", "cola", True, profile, published_shelf=published,
            aligned_stations=(station, digest), scan=partial(inspect, neighbors=a.add_column,
                                                            fixture_mode=a.fixture_control, published=published),
            disturbance=partial(bump, speed_budget=None, horizontal_direction=OUTER_EDGE_DIRECTION))
    finally:
        del IMPULSES[profile]


if __name__ == "__main__":
    main()
