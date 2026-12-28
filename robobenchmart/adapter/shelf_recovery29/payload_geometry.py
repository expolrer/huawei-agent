"""Register the observed package against depth and known scene geometry."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from radial_pose import axes, upright_to
from recovery import Rejected


def visual_matrix(view):
    pose = np.eye(4)
    pose[:3, :3] = upright_to(view["upright"])
    pose[:3, 3] = view["origin_m"]
    return pose


class PayloadScene:
    def __init__(self, world, planner, frame, label):
        from mplib.collision_detection.fcl import CollisionRequest

        item = world.get_object(label)
        if item is None:
            raise Rejected("target catalog collision geometry is missing")
        self.label = label
        self.shapes, self.offsets = item.shapes, item.shape_poses
        self.obstacles = [(n, world.get_object(n)) for n in sorted(world.get_object_names()) if n != label]
        self.plan_from_slot = planner.world_from_plan.inv().to_transformation_matrix() @ frame
        self.request = CollisionRequest(num_max_contacts=32, enable_contact=True)

    def contacts(self, pose):
        import mplib
        from mplib.collision_detection.fcl import FCLObject, collide

        matrix = self.plan_from_slot @ pose
        q = Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
        proxy = FCLObject(self.label, mplib.Pose(p=matrix[:3, 3], q=q), self.shapes, self.offsets)
        found = []
        for label, obstacle in self.obstacles:
            result = collide(proxy, obstacle, self.request)
            if result.is_collision():
                depths = [float(c.penetration_depth) for c in result.get_contacts()]
                depth = max(depths) if depths and np.isfinite(depths).all() and min(depths) >= 0 else None
                found.append(dict(obstacle=label, depth_m=depth))
        return found


def support_only(contacts):
    return all(c["depth_m"] is not None and c["depth_m"] <= .003
               and any(s in c["obstacle"] for s in ("mixed_shelf", "feed_", "cola_guide_"))
               for c in contacts)


def refine_pose(scene, view, profile, points, depth_views):
    """Search bounded pose perturbations with observation and contact gates."""
    if len(points) < 64 or not depth_views:
        raise Rejected("package refinement requires measured surface and depth views")
    start = visual_matrix(view)
    center = start[:3, 3] + start[:3, 2] * profile.z[-1] / 2
    u, v = axes(start[:3, 2])
    surface = profile.support_points(96)
    ranked = []
    deltas = np.array(list(product(np.arange(-.008, .0081, .002), repeat=3)))
    deltas = deltas[np.linalg.norm(deltas, axis=1) <= .00801]
    for pitch, roll in product(np.deg2rad((-2., -1., 0., 1., 2.)), repeat=2):
        up = Rotation.from_rotvec(pitch * u + roll * v).apply(start[:3, 2])
        rotation = upright_to(up)
        for delta in deltas:
            position = center + delta - up * profile.z[-1] / 2
            rel = points - position
            h = np.einsum("ij,j->i", rel, up)
            r = np.linalg.norm(rel - h[:, None] * up, axis=1)
            errors = profile.residual(np.c_[h, r])
            loss = float(np.sqrt(np.mean(np.minimum(errors, .012) ** 2)))
            if loss > view["error_m"] + .0008 or np.mean(errors < .005) < .92:
                continue
            score = loss + .04 * float(np.linalg.norm(delta)) + .004 * np.hypot(pitch, roll)
            ranked.append((score, loss, position, rotation))
    n_collision_free = 0
    for tested, (_, loss, position, rotation) in enumerate(sorted(ranked, key=lambda row: row[0]), 1):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rotation, position
        contacts = scene.contacts(pose)
        if not support_only(contacts):
            continue
        n_collision_free += 1
        conflicts = [v.conflict(surface @ rotation.T + position) for v in depth_views]
        evidence = [c for c in conflicts if c is not None]
        if not evidence or any(c["conflict_rate"] > .16 for c in evidence):
            continue
        return dict(view, error_m=loss, origin_m=position.tolist(), upright=rotation[:, 2].tolist(),
                    views=evidence, geometry_refit=dict(tested=tested, screened=len(ranked),
                                                        start_contacts=scene.contacts(start),
                                                        contacts=contacts))
    raise Rejected(f"no shelf-consistent depth fit: {len(ranked)} candidates, "
                   f"{n_collision_free} passed contact check")
