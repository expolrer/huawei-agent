"""Outer geometric bounds for a held can with incomplete RGB-D observations."""

from itertools import combinations, product
from math import comb

import numpy as np


def axes_from_angles(elevation, azimuth):
    return np.column_stack((np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth),
                            np.sin(elevation)))


def outside_cylinder(points, centers, axis, half_height, radius):
    rel = points[None, :, :] - centers[:, None, :]
    h = np.einsum("mni,mi->mn", rel, axis)
    r = np.sqrt(np.maximum(0., np.einsum("mni,mni->mn", rel, rel) - h * h))
    return np.hypot(np.maximum(abs(h) - half_height, 0.), np.maximum(r - radius, 0.))


def axial_correspondence_rejector(before, after, prior_center, prior_axis, *,
                                  prior_center_budget_m, prior_axis_budget_deg, point_budget_m,
                                  radial_check=False):
    """Only reject cells that cannot preserve enough measured surface coordinates."""
    before, after, prior_center, prior_axis = map(
        lambda v: np.asarray(v, float), (before, after, prior_center, prior_axis))
    if (before.shape != after.shape or before.ndim != 2 or before.shape[1] != 3 or len(before) < 8
            or not all(np.isfinite(v).all() for v in (before, after, prior_center, prior_axis))
            or not np.isclose(np.linalg.norm(prior_axis), 1., atol=.001)
            or prior_center_budget_m < 0. or not 0. <= prior_axis_budget_deg <= 90. or point_budget_m <= 0.):
        raise ValueError("invalid axial correspondence bounds")
    offset = before - prior_center
    observed_axial = offset @ prior_axis
    observed_radial = np.linalg.norm(offset - observed_axial[:, None] * prior_axis, axis=1)
    anchor_chord = 2. * np.sin(np.deg2rad(prior_axis_budget_deg) / 2.)
    anchor_budget = (prior_center_budget_m + 2. * point_budget_m
                     + np.linalg.norm(offset, axis=1) * anchor_chord)
    minimum = int(np.ceil(.70 * len(before)))

    def reject(centers, axes, widths, angular):
        delta = after[None, :, :] - centers[:, None, :]
        projected = np.einsum("mni,mi->mn", delta, axes)
        chord = 2. * np.sin(angular / 2.)
        error = anchor_budget + np.linalg.norm(widths) + np.linalg.norm(delta, axis=-1) * chord
        valid = abs(projected - observed_axial) <= error
        if radial_check:
            radial = np.linalg.norm(delta - projected[:, :, None] * axes[:, None, :], axis=2)
            valid &= abs(radial - observed_radial) <= error
        return np.count_nonzero(valid, axis=1) < minimum

    return reject


def closure_rotation_caps(before, after, prior_axis, *, prior_axis_budget_deg, point_budget_m,
                          minimum_fraction=.70, max_subsets=12_000):
    """Bound every viable rigid inlier subset; do not promote the winning RANSAC fit."""
    from recovery import rigid

    before, after, prior_axis = map(lambda x: np.asarray(x, float), (before, after, prior_axis))
    if (before.ndim != 2 or before.shape[1:] != (3,) or before.shape != after.shape
            or len(before) < 8 or not all(np.isfinite(x).all() for x in (before, after, prior_axis))
            or not np.isclose(np.linalg.norm(prior_axis), 1., atol=.001)
            or not 0. < minimum_fraction <= 1. or not 0. <= prior_axis_budget_deg <= 90.
            or point_budget_m <= 0.):
        raise ValueError("invalid rotation-cap inputs")
    k = max(3, int(np.ceil(minimum_fraction * len(before))))
    total = comb(len(before), k)
    if total > max_subsets:
        return dict(status="rotation_caps_budget_exceeded", inlier_subsets=total), None
    residual_bound = np.sqrt(k) * (2. * point_budget_m)
    anchors, halfangles = [], []
    for subset in combinations(range(len(before)), k):
        p, q = before[list(subset)], after[list(subset)]
        p = p - p.mean(0)
        q = q - q.mean(0)
        rotation, translation = rigid(p, q)
        aligned = p @ rotation.T
        rms = np.linalg.norm(aligned + translation - q)
        if rms > residual_bound + 1e-10:
            continue
        cross = aligned.T @ q
        symmetric = .5 * (cross + cross.T)
        spectrum = np.linalg.eigvalsh(symmetric)
        transverse = float(spectrum[0] + spectrum[1])
        # The centered Procrustes optimum has a symmetric cross matrix. The
        # squared cost of a rotation displaced by theta grows by at least
        # 4 sin(theta/2)^2 times its two smallest eigenvalues.
        if transverse <= 0. or np.linalg.norm(cross - symmetric) > 1e-10:
            limit = np.pi
        else:
            slack = max(0., residual_bound**2 - rms**2) + 1e-9
            limit = 2. * np.arcsin(min(1., np.sqrt(slack / (4. * transverse))))
        anchors.append(rotation @ prior_axis)
        halfangles.append(min(np.pi, limit + np.deg2rad(prior_axis_budget_deg)))
    if not anchors:
        return dict(status="no_rigid_subset_within_error_budget", inlier_subsets=total), None
    anchors, halfangles = np.asarray(anchors), np.asarray(halfangles)
    # Collapse to one cap containing their union. This only enlarges the allowed set.
    center = anchors.mean(axis=0)
    if np.linalg.norm(center) < 1e-5:
        return dict(status="rotation_caps_no_directional_bound", inlier_subsets=total), None
    center /= np.linalg.norm(center)
    bound = min(np.pi, float(np.max(np.arccos(np.clip(anchors @ center, -1., 1.)) + halfangles)))
    stats = dict(status="rotation_cap_computed", inlier_subsets=total, viable_subsets=len(anchors),
                 required_inliers=k, half_angle_deg=float(np.rad2deg(bound)),
                 cap_axis_slot=center.tolist(), widest_subset_deg=float(np.rad2deg(halfangles.max())))

    def reject(centers, axes, widths, angular):
        return axes @ center < np.cos(min(np.pi, bound + angular)) - 1e-12

    return stats, reject


def signed_axis_rotation_rejector(before, after, prior_axis, *, prior_axis_budget_deg, point_budget_m,
                                 minimum_fraction=.70, max_subsets=12_000):
    """Bound the signed axis directly while allowing arbitrary axial roll."""
    from radial_pose import axes as perpendicular_axes

    before, after, axis = map(lambda v: np.asarray(v, float), (before, after, prior_axis))
    if (before.ndim != 2 or before.shape[1:] != (3,) or before.shape != after.shape
            or len(before) < 8 or not all(np.isfinite(x).all() for x in (before, after, axis))
            or not np.isclose(np.linalg.norm(axis), 1., atol=.001) or not 0. < minimum_fraction <= 1.
            or not 0. <= prior_axis_budget_deg <= 90. or point_budget_m <= 0.):
        raise ValueError("invalid signed-axis correspondence bounds")
    k = int(np.ceil(minimum_fraction * len(before)))
    total = comb(len(before), k)
    if k < 3 or total > max_subsets:
        return dict(status="signed_axis_subset_budget_exceeded", inlier_subsets=total), None
    idx = np.array(list(combinations(range(len(before)), k)), dtype=int)
    p, q = before[idx], after[idx]
    p, q = p - p.mean(axis=1, keepdims=True), q - q.mean(axis=1, keepdims=True)
    pbase = np.column_stack((*perpendicular_axes(axis), axis))
    pnorm = np.linalg.norm(p, axis=(1, 2))
    normsum = pnorm**2 + np.sum(q * q, axis=(1, 2))
    cross = np.einsum("mni,mnj->mij", p @ pbase, q)
    cache = {}

    def reject(centers, candidate_axes, widths, angular):
        blocked = []
        angle = min(np.pi, angular + np.deg2rad(prior_axis_budget_deg))
        allowed = (2. * point_budget_m * np.sqrt(k) + 2. * np.sin(angle / 2.) * pnorm)**2
        for a in candidate_axes:
            key = (angular, *a)
            if key not in cache:
                u, v = perpendicular_axes(a)
                # Fixed signed direction leaves one planar rotation. Maximize
                # its dot product analytically, without committing to any roll.
                m = cross @ np.column_stack((u, v, a))
                best = m[:, 2, 2] + np.hypot(m[:, 0, 0] + m[:, 1, 1], m[:, 0, 1] - m[:, 1, 0])
                lower_cost = np.maximum(0., normsum - 2. * best)
                cache[key] = not np.any(lower_cost <= allowed + 1e-9)
            blocked.append(cache[key])
        return np.asarray(blocked, dtype=bool)

    flip = bool(reject(None, np.stack((-axis,)), None, 0.)[0])
    # Cover a neighborhood, not just the single exact reversed direction.
    pole = -axis
    first, second = perpendicular_axes(pole)
    rings = np.deg2rad(np.arange(0., 16., 1.))
    sectors = np.deg2rad(np.arange(0., 361., 10.))
    excluded_by_ring = []
    for inner, outer in zip(rings, rings[1:]):
        theta = .5 * (inner + outer)
        phi = .5 * (sectors[:-1] + sectors[1:])
        directions = (np.cos(theta) * pole + np.sin(theta)
                      * (np.cos(phi)[:, None] * first + np.sin(phi)[:, None] * second))
        # Bound the spherical path by a meridian arc plus a parallel arc.
        cell_width = .5 * (outer - inner) + np.deg2rad(5.) * np.sin(outer)
        excluded_by_ring.append(bool(reject(None, directions, None, cell_width).all()))
    excluded_prefix = next((i for i, excluded in enumerate(excluded_by_ring) if not excluded),
                           len(excluded_by_ring))
    return dict(status="signed_axis_check_ready", inlier_subsets=total, required_inliers=k,
                exact_preclose_axis_flip_excluded=flip, reversed_neighborhood_excluded_deg=excluded_prefix,
                tested_reversed_neighborhood_deg=15), reject


def can_pose_envelope(points, pads, half_height, radius, reference_axis, *, tolerance_m=.003,
                      max_cells=140_000, reject_free_space=None, inner_spine=None, reject_axial=None,
                      reject_fixture=None, cell_sink=None):
    """Cull impossible cells only; keep the full yaw, elevation and axial-roll domain."""
    points, pads = np.asarray(points, float), np.asarray(pads, float)
    if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 25
            or pads.shape != (2, 2, 3) or not np.isfinite(points).all() or not np.isfinite(pads).all()
            or np.any(pads[:, 0] > pads[:, 1]) or min(half_height, radius, tolerance_m) <= 0.):
        raise ValueError("invalid wrist surface or measured pad geometry")
    size = float(np.hypot(half_height, radius))
    lo = np.max(pads[:, 0], axis=0) - size - tolerance_m
    hi = np.min(pads[:, 1], axis=0) + size + tolerance_m
    if np.any(lo >= hi):
        return dict(status="pad_bounds_inconsistent")
    intervals = [np.linspace(a, b, max(2, int(np.ceil((b - a) / .018)) + 1)) for a, b in zip(lo, hi)]
    intervals += [np.linspace(-np.pi / 2, np.pi / 2, 7), np.linspace(-np.pi, np.pi, 13)]
    mids = [(a[1:] + a[:-1]) * .5 for a in intervals]
    widths = np.array([(a[1] - a[0]) * .5 for a in intervals])
    cells = np.array(list(product(*mids)), dtype=float)
    required = int(np.ceil(.80 * len(points)))
    pad_centers = np.mean(pads, axis=1)
    pad_radius = .5 * np.linalg.norm(pads[:, 1] - pads[:, 0], axis=1)
    stages = []

    def retain(values, hw):
        # Include all possible centers and axes in each cell, not just its grid sample.
        inflate = np.linalg.norm(hw[:3]) + 2. * size * np.sin(np.sum(hw[3:]) / 2.) + tolerance_m
        kept = []
        contradicted = 0
        contradicted_surface = 0
        contradicted_axial = 0
        contradicted_fixture = 0
        for begin in range(0, len(values), 2048):
            group = values[begin:begin + 2048]
            centers = group[:, :3]
            axis = axes_from_angles(group[:, 3], group[:, 4])
            pal = outside_cylinder(pad_centers, centers, axis, half_height, radius)
            valid = np.all(pal <= pad_radius[None, :] + inflate, axis=1)
            idx = np.flatnonzero(valid)
            residual = outside_cylinder(points, centers[idx], axis[idx], half_height, radius)
            inside = residual <= inflate
            support = np.count_nonzero(inside, axis=1) >= required
            idx, inside = idx[support], inside[support]
            if reject_free_space is not None and len(idx):
                blocked = reject_free_space(centers[idx], axis[idx], hw[:3], float(np.sum(hw[3:])), tolerance_m)
                contradicted += int(np.count_nonzero(blocked))
                idx, inside = idx[~blocked], inside[~blocked]
            if inner_spine is not None and len(idx):
                from depth_free_space import buried_surface_samples

                buried = buried_surface_samples(points, centers[idx], axis[idx], hw[:3], float(np.sum(hw[3:])),
                                                 tolerance_m, inner_spine)
                valid_surface = np.count_nonzero(inside & ~buried, axis=1) >= required
                contradicted_surface += int(np.count_nonzero(~valid_surface))
                idx = idx[valid_surface]
            if reject_axial is not None and len(idx):
                blocked = reject_axial(centers[idx], axis[idx], hw[:3], float(np.sum(hw[3:])))
                contradicted_axial += int(np.count_nonzero(blocked))
                idx = idx[~blocked]
            if reject_fixture is not None and len(idx):
                blocked = reject_fixture(centers[idx], axis[idx], hw[:3], float(np.sum(hw[3:])))
                contradicted_fixture += int(np.count_nonzero(blocked))
                idx = idx[~blocked]
            kept.append(group[idx])
        return np.concatenate(kept, axis=0), contradicted, contradicted_surface, contradicted_axial, contradicted_fixture

    stop_reason = "refinement_limit"
    for refine in range(12):
        attended = len(cells)
        cells, contradicted, contradicted_surface, contradicted_axial, contradicted_fixture = retain(cells, widths)
        stages.append(dict(level=refine, evaluated=attended, retained=len(cells), half_widths=widths.tolist(),
                           rejected_by_free_space=contradicted, rejected_by_buried_surface=contradicted_surface,
                           rejected_by_axial_correspondence=contradicted_axial,
                           rejected_by_initial_fixed_fixture=contradicted_fixture))
        if not len(cells):
            return dict(status="observations_inconsistent", stages=stages)
        # Never discard a feasible cell only to meet the work budget.
        if refine == 11:
            break
        if len(cells) * 2 > max_cells:
            stop_reason = "cell_budget"
            break
        # Split the dimension contributing most to the positional uncertainty.
        impact = np.r_[widths[:3], size * widths[3:]]
        split = [int(np.argmax(impact))]
        options = np.array(list(product((-1., 1.), repeat=len(split))))
        widths[split] *= .5
        offsets = np.zeros((len(options), 5))
        offsets[:, split] = options * widths[split]
        cells = (cells[:, None, :] + offsets).reshape(-1, 5)

    axis = axes_from_angles(cells[:, 3], cells[:, 4])
    angular = float(np.sum(widths[3:]))
    extent = half_height * abs(axis) + radius * np.sqrt(np.maximum(0., 1. - axis**2))
    roll_inflate = 2. * size * np.sin(angular / 2.) + tolerance_m
    radii = extent + widths[:3] + roll_inflate
    boxes_lo, boxes_hi = cells[:, :3] - radii, cells[:, :3] + radii
    angles = np.arccos(np.clip(axis @ np.asarray(reference_axis), -1., 1.))
    possible_angle = np.clip([angles.min() - angular, angles.max() + angular], 0., np.pi)
    if cell_sink is not None:
        cell_sink(cells, widths)
    return dict(status="outer_pose_bounds", stages=stages, retained_cells=len(cells),
                stop_reason=stop_reason,
                center_bounds_slot_m=[(cells[:, :3].min(0) - widths[:3]).tolist(),
                                      (cells[:, :3].max(0) + widths[:3]).tolist()],
                axis_angle_from_preclose_deg=np.rad2deg(possible_angle).tolist(),
                payload_bounds_slot_m=[boxes_lo.min(0).tolist(), boxes_hi.max(0).tolist()],
                required_depth_inliers=required, wrist_points=len(points), tolerance_m=tolerance_m,
                half_height_m=half_height, radius_m=radius, motion_authorized=False)


def check_payload_bound(scene, bounds, motions, *, max_initial_report=12):
    """Veto a move on overlap with a conservative box containing every retained pose."""
    import mplib
    from mplib.collision_detection.fcl import Box, CollisionObject, CollisionRequest, FCLObject, collide
    from scipy.spatial.transform import Rotation

    lo, hi = np.asarray(bounds)
    shape = CollisionObject(Box(hi - lo))
    frame = scene.plan_from_slot
    request = CollisionRequest()
    for step, motion in enumerate(motions):
        transform = frame @ motion
        center = transform[:3, :3] @ (.5 * (lo + hi)) + transform[:3, 3]
        q = Rotation.from_matrix(transform[:3, :3]).as_quat()[[3, 0, 1, 2]]
        body = FCLObject("held_pose_outer_bound", mplib.Pose(p=center, q=q),
                         [shape], [mplib.Pose()])
        overlaps = [name for name, obs in scene.obstacles if collide(body, obs, request).is_collision()]
        if overlaps:
            return dict(status="payload_bound_overlaps_at_start" if step == 0 else "payload_bound_overlaps",
                        step=step, obstacles=overlaps[:max_initial_report],
                        total_obstacles=len(overlaps), motion_authorized=False)
    return dict(status="payload_bound_clear_samples_only", samples=len(motions), motion_authorized=False)


def audit_held_can_envelope(env, target, frame, frozen_file, asset, out, tip_track, jaw_evidence, *, endpoint=None):
    import trimesh
    from scipy.spatial.transform import Rotation

    from close_refit import depth_points, rgb_bins
    from depth_free_space import cad_inner_spine, multiview_free_space_rejector
    from grasp_visibility import shape_mesh
    from local_righting import rim_turn
    from radial_pose import RadialProfile, upright_to
    from shared_exit import SharedExitCheck

    if tip_track.get("status") != "signed_axis_tracked":
        return dict(status="no_signed_visual_reference", motion_authorized=False)
    bilateral = {"l_gripper_finger_link", "r_gripper_finger_link"}
    measured = {r["other"] for r in jaw_evidence.get("held_contact_audit", []) if r["max_impulse"] > .0005}
    if not bilateral <= measured:
        return dict(status="no_bilateral_contact_evidence", motion_authorized=False)
    observed = tip_track["final"]
    middle, axis = np.asarray(observed["center"]), np.asarray(observed["signed_axis"])
    palette = np.asarray(observed["color_signature"])
    model = RadialProfile.from_glb(asset)
    constraints = None
    signed_report = None
    if endpoint is not None:
        from held_cell_sweep import cell_sweep, scene_primitives

        if endpoint.get("status") != "held_endpoint_cross_checked":
            return dict(status="held_endpoint_unresolved_for_cell_audit", motion_authorized=False)
        pair = next((v.get("measured_pair_slots_m") for v in endpoint["direct_matches"]
                     if v["anchor_tick"] == 0), None)
        if pair is None:
            return dict(status="first_direct_match_unavailable_for_cell_audit", motion_authorized=False)
        budget = dict(prior_center_budget_m=.006, prior_axis_budget_deg=6., point_budget_m=.003)
        radial = axial_correspondence_rejector(pair["before"], pair["after"], middle, axis,
                                               radial_check=True, **budget)
        signed_report, signed = signed_axis_rotation_rejector(
            pair["before"], pair["after"], axis, prior_axis_budget_deg=budget["prior_axis_budget_deg"],
            point_budget_m=budget["point_budget_m"])

        def constraints(c, a, w, t):
            rejected = radial(c, a, w, t)
            if signed is not None:
                rejected |= signed(c, a, w, t)
            return rejected
    checker = SharedExitCheck(env, target, frame, frozen_file)
    pp = checker.pp
    pp.robot.set_qpos(checker.start, True)
    checker.world.set_qpos_all(checker.start[checker.indices])
    slot_from_plan = np.linalg.inv(checker.scene.plan_from_slot)
    pads = {}
    for body in pp.robot.get_fcl_model().get_collision_objects():
        if body.name not in bilateral:
            continue
        hull = []
        for shape, rel in zip(body.shapes, body.shape_poses):
            mesh = shape_mesh(shape.get_collision_geometry())
            mesh.apply_transform(slot_from_plan @ (body.pose * rel).to_transformation_matrix())
            hull.append(mesh.vertices)
        verts = np.concatenate(hull)
        pads[body.name] = np.stack((verts.min(0), verts.max(0)))
    if set(pads) != bilateral:
        return dict(status="measured_pad_kinematics_missing", available=sorted(pads), motion_authorized=False)
    glyph = trimesh.load(asset, force="scene").to_mesh().vertices
    shapes = [glyph]
    for shape, rel in zip(checker.scene.shapes, checker.scene.offsets):
        mesh = shape_mesh(shape.get_collision_geometry())
        mesh.apply_transform(rel.to_transformation_matrix())
        shapes.append(mesh.vertices)
    vertices = np.concatenate(shapes)
    half = float(max(abs(vertices[:, 2] - model.z[-1] / 2.)))
    radius = float(max(np.linalg.norm(vertices[:, :2], axis=1)))
    local = np.linalg.inv(frame)
    spine = cad_inner_spine(asset, model.z[-1] / 2.)
    geometry, reject_fixture = None, None
    if endpoint is not None:
        from held_cell_sweep import initial_fixture_rejector

        geometry = scene_primitives(checker.scene)
        gate_names = {r["name"] for r in geometry if r["name"].startswith("cola_gate_") and r["boxes"]}
        if gate_names:
            reject_fixture = initial_fixture_rejector(geometry, gate_names, spine)
    with np.load(out / "shared_closed_rgbd.npz", allow_pickle=False) as obs:
        points, rgb, _ = depth_points(obs, "wrist", local, pixel_center=.5)
        reject_free_space = multiview_free_space_rejector(obs, local, spine)
    bins = rgb_bins(rgb)
    chosen = points[(bins != 12) & (palette[bins] > .075)
                    & (np.linalg.norm(points - middle, axis=1) <= np.hypot(half, radius) + .020)]
    if len(chosen) < 25:
        return dict(status="insufficient_color_matched_wrist_depth", points=len(chosen), motion_authorized=False)
    cells_for_sweep = []

    def stash(cells, widths):
        cells_for_sweep.extend((cells, widths))

    result = can_pose_envelope(chosen, [pads[name] for name in sorted(pads)], half, radius, axis,
                               reject_free_space=reject_free_space, inner_spine=spine, reject_axial=constraints,
                               reject_fixture=reject_fixture,
                               cell_sink=stash if endpoint is not None else None)
    result["cad_inner_spine_m"] = spine.tolist()
    if result["status"] != "outer_pose_bounds":
        return result
    if endpoint is not None:
        middle, axis = np.asarray(endpoint["center_slot_m"]), np.asarray(endpoint["signed_axis_slot"])
        result.update(signed_axis_constraint=signed_report, temporal_invariant_budget=budget)
    pose = np.eye(4)
    pose[:3, :3] = upright_to(axis)
    pose[:3, 3] = middle - .5 * model.z[-1] * axis
    turn_data = rim_turn(pose, model)
    if turn_data is None:
        return dict(result, short_turn=dict(status="no_righting_axis"))
    attitude, turn, rim = turn_data
    anchor = pose[:3, 3] + attitude.apply(rim)
    short_turn = turn * min(1., np.deg2rad(4.) / np.linalg.norm(turn))
    motions = [np.eye(4)]
    for s in np.linspace(0., 1., 17)[1:]:
        rot = Rotation.from_rotvec(s * short_turn).as_matrix()
        moved = np.eye(4)
        moved[:3, :3], moved[:3, 3] = rot, anchor - rot @ anchor
        motions.append(moved)
    sweep = check_payload_bound(checker.scene, result["payload_bounds_slot_m"], motions)
    if cells_for_sweep:
        import json

        with (out / "held_cell_scene_geometry.json").open("x") as handle:
            json.dump(dict(obstacles=geometry, pivot_slot_m=anchor.tolist(), turn_slot_rad=short_turn.tolist(),
                           audit_only=True), handle, indent=2)
        result["initial_fixture_filter_labels"] = sorted(gate_names)
        result["cellwise_short_turn"] = cell_sweep(*cells_for_sweep, half, radius, spine, geometry,
                                                   anchor, short_turn, exact_box_labels=gate_names)
    return dict(result, pad_bounds_slot_m=[pads[n].tolist() for n in sorted(pads)],
                measured_jaws_m=jaw_evidence["measured_jaws_m"],
                short_turn=sweep, checked_turn_deg=float(np.rad2deg(np.linalg.norm(short_turn))),
                arm_sweep="not_admitted_by_payload_uncertainty", used_for_control=False)
