"""Collision audit of individual uncertain payload cells, not their union box."""

import numpy as np
from scipy.spatial.transform import Rotation

from held_pose_envelope import axes_from_angles


def scene_primitives(scene):
    """Export exact fixture boxes and conservative bounds of mesh obstacles."""
    from grasp_visibility import shape_mesh

    slot_from_plan = np.linalg.inv(scene.plan_from_slot)
    groups = []
    for name, obstacle in scene.obstacles:
        lo, hi = [], []
        boxes = []
        unsupported = False
        for shape, rel in zip(obstacle.shapes, obstacle.shape_poses):
            transform = slot_from_plan @ (obstacle.pose * rel).to_transformation_matrix()
            geom = shape.get_collision_geometry()
            if type(geom).__name__ == "Box":
                half = np.asarray(geom.side, dtype=float) / 2.
                xyz, basis = transform[:3, 3], transform[:3, :3]
                extent = abs(basis) @ half
                lo.append(xyz - extent)
                hi.append(xyz + extent)
                boxes.append(dict(center=xyz.tolist(), basis=basis.tolist(), half=half.tolist()))
            else:
                try:
                    mesh = shape_mesh(geom)
                except ValueError:
                    unsupported = True
                    continue
                mesh.apply_transform(transform)
                if not len(mesh.vertices):
                    unsupported = True
                    continue
                lo.append(mesh.bounds[0] - .002)
                hi.append(mesh.bounds[1] + .002)
        if unsupported or not lo:
            groups.append(dict(name=name, bounds=None, boxes=boxes))
        else:
            groups.append(dict(name=name, bounds=[np.min(lo, axis=0).tolist(), np.max(hi, axis=0).tolist()],
                               boxes=boxes))
    return groups


def exact_boxes(obstacles, names):
    return [tuple(np.asarray(box[key]) for key in ("center", "basis", "half"))
            for obs in obstacles if obs["name"] in names for box in obs["boxes"]]


def inner_spheres(spine, center_radius, angular_chord, tolerance_m):
    return [(d, r - center_radius - abs(d) * angular_chord - tolerance_m)
            for d, r in spine if r > center_radius + abs(d) * angular_chord + tolerance_m]


def inner_box_overlap(centers, axes, spheres, boxes, tolerance_m):
    overlaps = np.zeros(len(centers), dtype=bool)
    for xyz, basis, half in boxes:
        for axial, radius in spheres:
            v = (centers + axial * axes - xyz) @ basis
            distance = np.linalg.norm(np.maximum(abs(v) - half, 0.), axis=1)
            overlaps |= distance + tolerance_m < radius
    return overlaps


def initial_fixture_rejector(obstacles, names, spine, *, tolerance_m=.003):
    """Exclude only guaranteed solid overlap, not possible support contact."""
    boxes = exact_boxes(obstacles, names)
    if not boxes:
        raise ValueError("no registered fixed boxes for initial-state check")

    def reject(centers, axes, widths, angular):
        spheres = inner_spheres(spine, np.linalg.norm(widths), 2. * np.sin(angular / 2.), tolerance_m)
        return inner_box_overlap(centers, axes, spheres, boxes, tolerance_m)

    return reject


def cell_sweep(cells, widths, half_height, radius, spine, obstacles, pivot, turn, *, tolerance_m=.003,
               exact_box_labels=(), turn_translation=None):
    if len(cells) == 0:
        return dict(status="no_candidate_cells")
    n = len(cells)
    centers, axes = cells[:, :3], axes_from_angles(cells[:, 3], cells[:, 4])
    center_radius = np.linalg.norm(widths[:3])
    angular_chord = 2. * np.sin(np.sum(widths[3:]) / 2.)
    size = np.hypot(half_height, radius)
    inner = inner_spheres(spine, center_radius, angular_chord, tolerance_m)
    payload_radius = size * angular_chord + center_radius + tolerance_m
    theta = np.linalg.norm(turn)
    segments = max(1, int(np.ceil(np.rad2deg(theta) / .25)))
    translation = np.zeros(3) if turn_translation is None else np.asarray(turn_translation, float)
    if translation.shape != (3,) or not np.isfinite(translation).all() or np.linalg.norm(translation) > .006:
        raise ValueError("short-turn translation must be at most 6 mm")
    max_reach = float(np.max(np.linalg.norm(centers - pivot, axis=1))) + size + center_radius
    intermediate_pad = 2. * max_reach * np.sin(theta / (4. * segments)) + np.linalg.norm(translation) / (2. * segments)
    checked = []
    ever_outer, ever_inner = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    ever_fixed_outer = np.zeros(n, dtype=bool)
    newly_inner_after_clear = np.zeros(n, dtype=bool)
    progress = np.linspace(0., 1., segments + 1)
    rotations = Rotation.from_rotvec(progress[:, None] * turn).as_matrix()
    transformed = []
    for s, rot in zip(progress, rotations):
        c, a = (centers - pivot) @ rot.T + pivot + s * translation, axes @ rot.T
        extent = half_height * np.abs(a) + radius * np.sqrt(np.maximum(0., 1. - a*a)) + payload_radius
        transformed.append((c, a, extent))
    for obstacle in obstacles:
        initial_outer, initial_inner = None, None
        swept_outer, swept_inner, new_inner = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        new_certainty = np.zeros(n, dtype=bool)
        earliest = None
        aabb = obstacle["bounds"]
        boxes = exact_boxes((obstacle,), {obstacle["name"]})
        for step, (c, a, extent) in enumerate(transformed):
            if aabb is None:
                outer = np.ones(n, dtype=bool)
                at_sample = outer
            else:
                lo, hi = aabb
                at_sample = np.all((c + extent >= lo) & (c - extent <= hi), axis=1)
                outer = np.all((c + extent + intermediate_pad >= lo)
                               & (c - extent - intermediate_pad <= hi), axis=1)
            if boxes and obstacle["name"] in exact_box_labels:
                projected_static = np.zeros(n, dtype=bool)
                projected_sweep = np.zeros(n, dtype=bool)
                ids = np.flatnonzero(outer)
                for xyz, basis, half in boxes:
                    cap = a[ids] @ basis
                    tip = np.abs((c[ids] - xyz) @ basis)
                    size_on_face = (half + half_height * np.abs(cap)
                                    + radius * np.sqrt(np.maximum(0., 1. - cap*cap)) + payload_radius)
                    projected_static[ids] |= np.all(tip <= size_on_face, axis=1)
                    projected_sweep[ids] |= np.all(tip <= size_on_face + intermediate_pad, axis=1)
                at_sample &= projected_static
                outer &= projected_sweep
            swept_outer |= outer
            sure = np.zeros(n, dtype=bool)
            pick = np.flatnonzero(at_sample)
            sure[pick] = inner_box_overlap(c[pick], a[pick], inner, boxes, tolerance_m)
            swept_inner |= sure
            if step == 0:
                initial_outer, initial_inner = at_sample, sure
            else:
                new_inner |= sure & ~initial_outer
                new_certainty |= sure & ~initial_inner
                if earliest is None and new_inner.any():
                    earliest = float(np.rad2deg(theta) * step / segments)
        if swept_outer.any() or swept_inner.any():
            checked.append(dict(obstacle=obstacle["name"], start_outer=int(initial_outer.sum()),
                                continuous_outer=int(swept_outer.sum()), start_inner=int(initial_inner.sum()),
                                sampled_inner=int(swept_inner.sum()), new_inner_from_clear=int(new_inner.sum()),
                                newly_certified_inner_overlap=int(new_certainty.sum()),
                                first_new_inner_deg=earliest, exact_boxes=len(boxes)))
        ever_outer |= swept_outer
        if obstacle["name"] in exact_box_labels:
            ever_fixed_outer |= swept_outer
        ever_inner |= swept_inner
        newly_inner_after_clear |= new_inner
    checked.sort(key=lambda row: (row["new_inner_from_clear"], row["sampled_inner"], row["continuous_outer"]),
                 reverse=True)
    return dict(status="cellwise_payload_sweep_audit", cells=n, spatial_halfwidths_m=widths[:3].tolist(),
                direction_cell_radius_deg=float(np.rad2deg(np.sum(widths[3:]))),
                turn_translation_slot_m=translation.tolist(),
                swept_aabb_padding_m=intermediate_pad, sampled_rotations=segments + 1,
                continuous_clear_cells=int(np.count_nonzero(~ever_outer)),
                continuous_clear_at_selected_fixed_boxes=int(np.count_nonzero(~ever_fixed_outer)),
                sampled_inner_overlap_cells=int(ever_inner.sum()),
                cells_with_new_inner_overlap_after_clear_start=int(newly_inner_after_clear.sum()),
                obstacle_breakdown=checked, motion_authorized=False)
