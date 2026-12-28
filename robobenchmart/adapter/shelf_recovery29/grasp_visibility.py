"""Predict observability in closed-jaw geometry before admitting a grasp."""

import numpy as np
import trimesh

from dataset_station import as_array
from recovery import Rejected


def shape_mesh(shape):
    kind = type(shape).__name__
    if kind == "BVHModel":
        faces = [[t[0], t[1], t[2]] for t in shape.get_faces()]
        return trimesh.Trimesh(vertices=shape.get_vertices(), faces=faces, process=False)
    if kind == "Convex":
        return trimesh.Trimesh(vertices=shape.get_vertices(), process=False).convex_hull
    if kind == "Box":
        return trimesh.creation.box(extents=shape.side)
    if kind == "Sphere":
        return trimesh.creation.icosphere(subdivisions=1, radius=shape.radius * 1.09)
    if kind == "Cylinder":
        return trimesh.creation.cylinder(radius=shape.radius * 1.01, height=shape.lz, sections=24)
    if kind == "Capsule":
        mesh = trimesh.creation.capsule(radius=shape.radius * 1.03, height=shape.lz, count=[16, 16])
        mesh.apply_translation(-mesh.bounds.mean(0))
        return mesh
    if kind in ("Plane", "Halfspace"):
        mesh = trimesh.creation.box(extents=(16., 16., .002))
        mesh.apply_transform(trimesh.geometry.align_vectors([0., 0., 1.], shape.n))
        mesh.apply_translation(np.asarray(shape.n) * shape.d)
        return mesh
    raise Rejected(f"no conservative occlusion mesh for {kind}")


def camera_packet(obs, camera):
    packet = obs["sensor_param"][camera]
    cam = as_array(packet["cam2world_gl"])[0] @ np.diag([1., -1., -1., 1.])
    rgb = as_array(obs["sensor_data"][camera]["rgb"])
    return cam, as_array(packet["intrinsic_cv"])[0], rgb.shape[1:3]


def nearest_hits(mesh, origin, directions):
    if not len(mesh.faces) or not len(directions):
        return np.full(len(directions), np.inf)
    hits, which, _ = mesh.ray.intersects_location(
        np.broadcast_to(origin, directions.shape).copy(), directions, multiple_hits=True)
    distance = np.einsum("ij,ij->i", hits - origin, directions[which])
    depth = np.full(len(directions), np.inf)
    forward = distance > .010
    np.minimum.at(depth, which[forward], distance[forward])
    return depth


def outside_occluder_depth(mesh, eye, points, clearance=.006):
    ray = points - eye
    distance = np.linalg.norm(ray, axis=1)
    if np.any(distance < .01):
        raise Rejected("invalid near-camera point in held refit")
    cut = nearest_hits(mesh, eye, ray / distance[:, None])
    return cut > distance + clearance


def predicted_pixels(mesh, occluders, pose, intrinsic, shape, up, middle, palette=None, contrasts=()):
    eye = pose[:3, 3]
    in_camera = (mesh.vertices - eye) @ pose[:3, :3]
    if in_camera[:, 2].min() < .02:
        return dict(target_pixels=0, visible_pixels=0, visible_span_m=0.)
    pixels = in_camera @ intrinsic.T
    pixels = pixels[:, :2] / pixels[:, 2:3]
    lo = np.maximum(np.floor(pixels.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(pixels.max(0)).astype(int) + 1, shape[::-1])
    if np.any(hi <= lo):
        return dict(target_pixels=0, visible_pixels=0, visible_span_m=0.)
    y, x = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
    rays = np.linalg.solve(intrinsic, np.stack((x.ravel(), y.ravel(), np.ones(x.size)))).T
    rays = rays @ pose[:3, :3].T
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    distances = nearest_hits(mesh, eye, rays)
    valid = np.isfinite(distances)
    rays, distances = rays[valid], distances[valid]
    if not len(distances):
        return dict(target_pixels=0, visible_pixels=0, visible_span_m=0.)
    cut = nearest_hits(occluders, eye, rays)
    good = cut > distances + .003
    rays, distances = rays[good], distances[good]
    points = eye + rays * distances[:, None]
    visible_geometry = len(points)
    if palette is not None and len(points):
        keep = match_rendered_texture(mesh, eye, rays, distances, palette)
        points, rays, distances = points[keep], rays[keep], distances[keep]
        bins = np.unique(np.floor(points / .0025).astype(int), axis=0, return_index=True)[1]
        points, rays, distances = points[bins], rays[bins], distances[bins]
    span = float(np.ptp(np.quantile((points - middle) @ up, [.05, .95]))) if len(points) >= 8 else 0.
    report = dict(target_pixels=int(valid.sum()), visible_pixels=len(points), visible_span_m=span,
                  geometric_visible_pixels=visible_geometry)
    if contrasts:
        optical = rays @ pose[:3, 2]
        values = []
        for transform in contrasts:
            r, d = transform[:3, :3], transform[:3, 3]
            other = nearest_hits(mesh, (eye - d) @ r, rays @ r)
            common = np.isfinite(other)
            depth_delta = abs(other[common] - distances[common]) * optical[common]
            values.append(dict(common_pixels=int(common.sum()),
                               absolute_p90_m=float(np.quantile(depth_delta, .9)) if len(depth_delta) else None))
        report["pose_separation"] = values
    return report


def match_rendered_texture(mesh, eye, rays, nearest, palette):
    from close_refit import rgb_bins

    uv = getattr(mesh.visual, "uv", None)
    material = getattr(mesh.visual, "material", None)
    texture = getattr(material, "baseColorTexture", None)
    if uv is None or texture is None:
        raise Rejected("textured visibility needs a calibrated catalog texture")
    locations, ray_indices, triangles = mesh.ray.intersects_location(
        np.broadcast_to(eye, rays.shape).copy(), rays, multiple_hits=True)
    distance = np.einsum("ij,ij->i", locations - eye, rays[ray_indices])
    near = abs(distance - nearest[ray_indices]) < 1e-6
    result = np.zeros(len(rays), dtype=bool)
    if not near.any():
        return result
    triangles, locations = triangles[near], locations[near]
    weights = trimesh.triangles.points_to_barycentric(mesh.triangles[triangles], locations)
    uv_hit = np.einsum("ij,ijk->ik", weights, np.asarray(uv)[mesh.faces[triangles]])
    rgb = np.asarray(texture.convert("RGB"))
    x = np.floor(np.mod(uv_hit[:, 0], 1.) * rgb.shape[1]).astype(int)
    y = np.clip(np.floor((1. - np.mod(uv_hit[:, 1], 1.)) * rgb.shape[0]).astype(int), 0, rgb.shape[0] - 1)
    bins = rgb_bins(rgb[y, x])
    result[ray_indices[near]] = (bins != 12) & (palette[bins] > .075)
    return result


class GraspVisibility:
    CAMERAS = {
        "head": ("left_base_camera_link", "head_camera_link"),
        "right_head": ("right_base_camera_link", "head_camera_link"),
        "wrist": ("fetch_hand", "gripper_link"),
    }

    def __init__(self, checker, asset):
        self.c = checker
        self.target = trimesh.load(asset, force="scene").to_mesh()
        self.height = float(self.target.bounds[1, 2] - self.target.bounds[0, 2])
        self.target.apply_translation([0., 0., -self.target.bounds[0, 2]])
        self.plan_from_world = checker.planner.world_from_plan.inv().to_transformation_matrix()
        self.cameras = {}
        obs = checker.b.get_obs()
        for label, (camera, mount) in self.CAMERAS.items():
            link = next(link for link in checker.b.agent.robot.get_links() if link.name == mount)
            world_from_mount = link.pose.sp.to_transformation_matrix()
            cal, k, shape = camera_packet(obs, camera)
            self.cameras[label] = (checker.pp.link_name_2_idx[mount], np.linalg.solve(world_from_mount, cal), k, shape)
        self.static = list(self.meshes(checker.scene.obstacles))

    def meshes(self, named_objects):
        for _, obj in named_objects:
            for shape, offset in zip(obj.shapes, obj.shape_poses):
                mesh = shape_mesh(shape.get_collision_geometry())
                mesh.apply_transform((obj.pose * offset).to_transformation_matrix())
                if len(mesh.faces):
                    yield mesh

    def state(self, q, head_offsets=None):
        pp, world = self.c.pp, self.c.world
        q = q.copy()
        if head_offsets is not None:
            names = pp.robot.get_user_joint_names()
            indices = [names.index(n) for n in ("head_pan_joint", "head_tilt_joint")]
            q[indices] += head_offsets
        pp.robot.set_qpos(q, True)
        world.set_qpos_all(q[self.c.indices])
        pp.pinocchio_model.compute_forward_kinematics(q)
        cameras = {k: (pp.pinocchio_model.get_link_pose(i).to_transformation_matrix() @ extr, intr, dims)
                   for k, (i, extr, intr, dims) in self.cameras.items()}
        robots = pp.robot.get_fcl_model().get_collision_objects()
        # Torso-frame FK and robot meshes must use the same closed starting q.
        occluders = list(self.meshes([(obj.name, obj) for obj in robots]))
        return cameras, occluders

    def verify_calibration(self):
        # Verify FK against actual pre-grasp RGB-D before using FK to predict
        # any future view. This does not observe the future actor pose.
        cameras, _ = self.state(self.c.start)
        obs = self.c.b.get_obs()
        for label, (camera, _) in self.CAMERAS.items():
            cal, _, _ = camera_packet(obs, camera)
            if np.max(np.abs(self.plan_from_world @ cal - cameras[label][0])) > .005:
                raise Rejected(f"virtual occlusion camera frame mismatch: {label}")

    def live_occluder_filter(self, slot_middle):
        """Exclude neutral pixels compatible with calibrated non-target surfaces."""
        self.verify_calibration()
        cameras, robot = self.state(self.c.start)
        frame = self.c.scene.plan_from_slot
        middle = frame[:3, :3] @ slot_middle + frame[:3, 3]
        occluders = {}
        for name, (camera, _, _) in cameras.items():
            eye = camera[:3, 3]
            direction = middle - eye
            distance = np.linalg.norm(direction)
            direction /= distance
            selected = []
            for obj in (*self.static, *robot):
                center = obj.bounds.mean(0)
                radius = np.linalg.norm(obj.extents) / 2.
                along = (center - eye) @ direction
                if (-radius < along < distance + radius + .10
                        and np.linalg.norm(center - eye - along * direction) <= radius + .12):
                    selected.append(obj)
            occluders[name] = (eye, trimesh.util.concatenate(selected))

        def keep(name, points_slot, camera_slot):
            eye, mesh = occluders[name]
            measured_eye = frame[:3, :3] @ camera_slot + frame[:3, 3]
            if np.linalg.norm(eye - measured_eye) > .003:
                raise Rejected(f"held RGB-D and measured robot are not co-temporal: {name}")
            points = points_slot @ frame[:3, :3].T + frame[:3, 3]
            return outside_occluder_depth(mesh, measured_eye, points)

        return keep

    def score(self, q, pose, *, head_offsets=None, palette=None, contrasts=(), head_only=False):
        cameras, occluders = self.state(q, head_offsets)
        visual = self.target.copy()
        m = self.c.scene.plan_from_slot @ pose
        visual.apply_transform(m)
        middle = m[:3, 3] + self.height / 2. * m[:3, 2]
        reports = {}
        for name, (camera, k, shape) in cameras.items():
            if head_only and name == "wrist":
                continue
            # Besides a narrow angular region, no occluder mesh should be
            # processed beyond the target's depth.
            eye = camera[:3, 3]
            direction = middle - eye
            distance = float(np.linalg.norm(direction))
            direction /= distance
            selected = []
            for obj in (*self.static, *occluders):
                center, radius = obj.bounds.mean(0), np.linalg.norm(obj.extents) / 2.
                along = (center - eye) @ direction
                if (-radius < along < distance + radius + .10
                        and np.linalg.norm(center - eye - along * direction) <= radius + .12):
                    selected.append(obj)
            merged = trimesh.util.concatenate(selected)
            reports[name] = predicted_pixels(visual, merged, camera, k, shape, m[:3, 2], middle, palette, contrasts)
        passed = [name for name, value in reports.items() if value["visible_pixels"] >= 18]
        enough = (len(passed) >= 2 and sum(reports[n]["visible_pixels"] for n in passed) >= 50
                  and any(reports[n]["visible_span_m"] >= .45 * self.height for n in passed))
        return dict(status="predicted_view_support" if enough else "insufficient_predicted_view_support",
                    views=reports)

    def stable_texture_windows(self, q, pose, palette):
        """Require an observation posture to work before committing to a grasp."""
        names = list(self.c.pp.robot.get_user_joint_names())
        indices = [names.index(n) for n in ("head_pan_joint", "head_tilt_joint")]
        windows = []
        for pan, tilt in (tuple(q[indices]), (-.27, .22), (.27, .22), (-.38, .27), (.38, .27)):
            offsets = np.array([pan, tilt]) - q[indices]
            votes = []
            # The end labels do not resolve axial twist. Both quarter turns
            # of the recorded shape must preserve sufficient useful surface.
            for twist in (0., 90., -90., 180.):
                rotated = np.asarray(pose).copy()
                turn = trimesh.transformations.rotation_matrix(np.deg2rad(twist), [0., 0., 1.])
                rotated = rotated @ turn
                votes.append(self.score(q, rotated, head_offsets=offsets, palette=palette))
            windows.append(dict(head_pan_tilt_rad=[float(pan), float(tilt)], twist_votes=votes,
                                passed=all(v["status"] == "predicted_view_support" for v in votes)))
        return windows
