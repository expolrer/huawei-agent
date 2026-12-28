"""Measure camera-mount stability and catalog/render/collision frame agreement."""

import numpy as np
from scipy.spatial.transform import Rotation

from grasp_visibility import GraspVisibility, camera_packet, shape_mesh
from pregrasp_check import load_planner
from recovery import Rejected


def transform_delta(reference, current):
    delta = np.linalg.solve(reference, current)
    return dict(translation_m=float(np.linalg.norm(delta[:3, 3])),
                rotation_deg=float(np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude())))


def mount_extrinsics(env):
    b = env.unwrapped
    obs = b.get_obs()
    links = {l.name: l for l in b.agent.robot.get_links()}
    result = {}
    for name, (camera, mount) in GraspVisibility.CAMERAS.items():
        pose, intrinsics, size = camera_packet(obs, camera)
        result[name] = (np.linalg.solve(links[mount].pose.sp.to_transformation_matrix(), pose),
                        intrinsics, size)
    return result


def mesh_in_actor_frame(actor):
    import trimesh
    from sapien.render import RenderBodyComponent

    if len(actor._objs) != 1:
        raise Rejected("geometry audit expects one physical target")
    entity = getattr(actor._objs[0], "entity", actor._objs[0])
    render = entity.find_component_by_type(RenderBodyComponent)
    if render is None:
        raise Rejected("target has no render mesh")
    sections = []
    frames = []
    root = actor.pose.sp.to_transformation_matrix()
    body = np.linalg.solve(root, render.entity_pose.to_transformation_matrix())
    for shape in render.render_shapes:
        transform = body @ shape.local_pose.to_transformation_matrix()
        scale = np.asarray(shape.scale)
        frames.append(dict(scale=scale.tolist(), actor_from_render_shape=transform.tolist(),
                           filename=str(shape.filename)))
        for part in shape.parts:
            mesh = trimesh.Trimesh(vertices=np.asarray(part.vertices) * scale,
                                   faces=np.asarray(part.triangles), process=False)
            mesh.apply_transform(transform)
            sections.append(mesh)
    if not sections:
        raise Rejected("target render component has no triangle geometry")
    return trimesh.util.concatenate(sections), frames


def compare_surfaces(first, second):
    from trimesh.proximity import closest_point

    result = {}
    for label, a, b in (("first_to_second", first, second), ("second_to_first", second, first)):
        points = np.r_[a.vertices, a.triangles_center]
        if len(points) > 500:
            points = points[np.linspace(0, len(points) - 1, 500, dtype=int)]
        _, distances, _ = closest_point(b, points)
        result[label] = {k: float(x) for k, x in zip(("p50_m", "p95_m", "max_m"),
                                                   np.quantile(distances, [.5, .95, 1.]))}
    result["bounds_delta_m"] = (second.bounds - first.bounds).tolist()
    return result


def audit_held_frames(env, target, asset, frozen_file, reference_cameras):
    import trimesh
    from dsynth.planning.utils import get_fcl_object_name

    measured_cameras = mount_extrinsics(env)
    camera = {}
    for name, (mount, k, dims) in measured_cameras.items():
        before, kb, dims_before = reference_cameras[name]
        camera[name] = dict(**transform_delta(before, mount), max_intrinsics_delta_px=float(np.max(abs(k - kb))),
                            image_shape_unchanged=tuple(dims) == tuple(dims_before))
    catalog = trimesh.load(asset, force="scene").to_mesh()
    render, shapes = mesh_in_actor_frame(target)
    physics_collision = target.get_collision_meshes(to_world_frame=False, first_only=True)
    planner = load_planner(env, frozen_file)
    world = planner.planner.planning_world
    box = world.get_object(get_fcl_object_name(target))
    if box is None:
        raise Rejected("target missing from planner collision scene")
    plan_sections = []
    for shape, offset in zip(box.shapes, box.shape_poses):
        mesh = shape_mesh(shape.get_collision_geometry())
        mesh.apply_transform(offset.to_transformation_matrix())
        plan_sections.append(mesh)
    planner_collision = trimesh.util.concatenate(plan_sections)
    marked = planner.world_from_plan.to_transformation_matrix() @ box.pose.to_transformation_matrix()
    return dict(mount_camera_drift=camera, render_shape_transforms=shapes,
                planner_vs_simulator_actor_root=transform_delta(target.pose.sp.to_transformation_matrix(), marked),
                catalog_bounds_m=catalog.bounds.tolist(), render_bounds_m=render.bounds.tolist(),
                physics_collision_bounds_m=physics_collision.bounds.tolist(),
                planner_collision_bounds_m=planner_collision.bounds.tolist(),
                catalog_vs_render=compare_surfaces(catalog, render),
                render_vs_physx=compare_surfaces(render, physics_collision),
                physx_vs_planner=compare_surfaces(physics_collision, planner_collision),
                actual_held_world_pose=target.pose.sp.to_transformation_matrix().tolist(),
                scope="independent simulation alignment audit, not input to motion or registration")
