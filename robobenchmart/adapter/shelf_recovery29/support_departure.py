"""Dry geometry checks for a held object leaving existing shelf support."""

from collections import Counter
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation


def departure_pose(start, half_height_m, shift, rotation_vector, fraction):
    """Apply the same center-relative motion to each starting pose hypothesis."""
    pose = np.array(start, dtype=float, copy=True)
    center = pose[:3, 3] + half_height_m * pose[:3, 2]
    pose[:3, :3] = Rotation.from_rotvec(fraction * rotation_vector).as_matrix() @ pose[:3, :3]
    pose[:3, 3] = center + fraction * shift - half_height_m * pose[:3, 2]
    return pose


def _contacts(scene, pose):
    depths = {}
    for row in scene.contacts(pose):
        name, depth = row["obstacle"], row["depth_m"]
        if depth is None or not np.isfinite(depth) or depth < 0.:
            return None
        depths[name] = max(depths.get(name, 0.), float(depth))
    return depths


def check_departure(scene, start, half_height_m, shift, rotation_vector, *,
                    supports, clearances, minimum_gain_m=.00015, sample_count=12):
    """Allow only verified support contact to shrink and disappear.

    This check considers one catalog pose, not the moving arm or uncertain
    pose between samples. It cannot authorize physical execution.
    """
    shift = np.asarray(shift, dtype=float)
    rotation_vector = np.asarray(rotation_vector, dtype=float)
    start = np.asarray(start, dtype=float)
    if (shift.shape != (3,) or rotation_vector.shape != (3,) or start.shape != (4, 4)
            or not all(np.isfinite(x).all() for x in (shift, rotation_vector, start))
            or not .02 <= half_height_m <= .25 or not 8 <= sample_count <= 32
            or np.linalg.norm(shift) > .0033 or np.linalg.norm(rotation_vector) > np.deg2rad(1.8)
            or not np.isfinite(minimum_gain_m) or not 0. <= minimum_gain_m <= .003):
        raise ValueError("departure must be a bounded, finite pose adjustment")
    initial = _contacts(scene, start)
    if initial is None or set(initial) - supports or any(d > .003 for d in initial.values()):
        return dict(status="starting_contact_not_admitted", initial_contacts=initial)

    def gaps(pose):
        return np.array([check(pose) for check in clearances.values()], dtype=float)

    baseline = gaps(start)
    if not len(baseline) or not np.isfinite(baseline).all() or np.min(baseline) < 0.:
        return dict(status="starting_clearance_not_admitted", gaps_m=baseline.tolist())
    endpoint = departure_pose(start, half_height_m, shift, rotation_vector, 1.)
    gain = gaps(endpoint) - baseline
    if not np.isfinite(gain).all() or np.min(gain) < minimum_gain_m:
        return dict(status="insufficient_endpoint_clearance_gain", gains_m=gain.tolist())

    active = initial
    floor = baseline.copy()
    for i in range(1, sample_count + 1):
        pose = departure_pose(start, half_height_m, shift, rotation_vector, i / sample_count)
        found = _contacts(scene, pose)
        if found is None:
            return dict(status="uncertain_support_contact", sample=i)
        if set(found) - active.keys():
            return dict(status="new_or_renewed_contact", sample=i, contacts=found)
        if any(depth > active[name] + 1e-6 for name, depth in found.items()):
            return dict(status="support_contact_increased", sample=i, contacts=found)
        active = {name: min(depth, active[name]) for name, depth in found.items()}
        distances = gaps(pose)
        if not np.isfinite(distances).all() or np.any(distances < floor - 1e-6):
            return dict(status="clearance_decreased", sample=i, gaps_m=distances.tolist())
        floor = np.maximum(floor, distances)
    if active:
        return dict(status="support_did_not_clear", contacts=active)
    return dict(status="dry_departure_geometry_passed", gains_m=gain.tolist(),
                initial_contacts=initial, endpoint_slot=endpoint.tolist())


def scan_departure(scene, poses, half_height_m, *, supports, clearances, keep=8):
    """Screen the same motion against every supplied start pose."""
    poses = tuple(np.asarray(p, dtype=float) for p in poses)
    if not poses or not 1 <= keep <= 16:
        raise ValueError("a departure scan needs pose hypotheses and a bounded shortlist")
    starts = [_contacts(scene, pose) for pose in poses]
    if any(rows is None or set(rows) - supports or any(d > .003 for d in rows.values()) for rows in starts):
        return dict(status="start_set_rejected", start_contacts=starts, candidates=[], motion_authorized=False)
    tested = 0
    passed = []
    reasons = Counter()
    variants = [(0., 0., 0.)]
    variants += [tuple(r * axis) for axis in np.eye(3) for r in (-1.5, -.75, .75, 1.5)]
    variants += [(x, y, 0.) for x, y in product((-.75, .75), repeat=2)]
    for angles in variants:
        rotation = np.deg2rad(angles)
        for x, y, z in product((-1.5, -.75, 0., .75, 1.5), (-1.5, -.75, 0., .75, 1.5), (0., .6, 1.2, 2.)):
            shift = .001 * np.array([x, y, z])
            tested += 1
            gains = []
            for pose in poses:
                row = check_departure(scene, pose, half_height_m, shift, rotation,
                                      supports=supports, clearances=clearances)
                if row["status"] != "dry_departure_geometry_passed":
                    reasons[row["status"]] += 1
                    break
                gains.append(row["gains_m"])
            else:
                passed.append(dict(shift_slot_m=shift.tolist(), rotation_vector_rad=rotation.tolist(),
                                   minimum_gain_m=float(np.min(gains)), gains_m=gains))
    passed.sort(key=lambda row: -row["minimum_gain_m"])
    return dict(status="dry_departure_candidates" if passed else "no_dry_departure_candidate",
                start_contacts=starts, checked=tested, eligible=len(passed), rejection_counts=dict(reasons),
                clearance_names=list(clearances), candidates=passed[:keep], motion_authorized=False)


def staged_departure(scene, poses, half_height_m, *, supports, clearances,
                     goal_gain_m=.00045, beam=24, max_edges=18):
    """Search a connected dry path without trading away starting clearance.

    Intermediate extra clearance can be used by a later edge. Existing support
    contact must still shrink, and a detached surface cannot be touched again.
    """
    poses = tuple(np.asarray(p, dtype=float) for p in poses)
    if (not poses or any(p.shape != (4, 4) or not np.isfinite(p).all() for p in poses)
            or not .02 <= half_height_m <= .25 or not clearances
            or not 1 <= beam <= 48 or not 1 <= max_edges <= 32 or not .0001 <= goal_gain_m <= .003):
        raise ValueError("invalid or unbounded staged departure")
    zero = (0,) * 6
    subdivisions = 4
    increments = np.array([v for v in product((-1, 0, 1), repeat=6)
                           if 1 <= sum(abs(x) for x in v) <= 2], dtype=int)
    scale = np.r_[[.00035] * 3, [np.deg2rad(.24)] * 3]
    bounds = np.array([18, 18, 16, 15, 15, 15])
    reasons = Counter()
    cache = {}

    def sample(key):
        if key not in cache:
            motion = np.asarray(key, dtype=float) / subdivisions * scale
            observations = []
            for start in poses:
                pose = departure_pose(start, half_height_m, motion[:3], motion[3:], 1.)
                depths = _contacts(scene, pose)
                gaps = np.array([measure(pose) for measure in clearances.values()], dtype=float)
                observations.append((depths, gaps))
            cache[key] = observations
        return cache[key]

    start = sample(zero)
    init_contacts = [c for c, _ in start]
    baselines = np.stack([g for _, g in start])
    base_result = dict(start_contacts=init_contacts, starting_clearance_m=baselines.tolist(),
                       clearance_names=list(clearances), motion_authorized=False)
    if any(c is None or set(c) - supports or any(d > .003 for d in c.values()) for c in init_contacts):
        return dict(base_result, status="staged_start_contacts_rejected")
    if not np.isfinite(baselines).all() or np.any(baselines < 0.):
        return dict(base_result, status="staged_start_clearance_rejected")

    def edge(a, b, contacts):
        a, b = np.array(a), np.array(b)
        trace = []
        for index in range(1, subdivisions + 1):
            observation = sample(tuple(subdivisions * a + index * (b - a)))
            active = []
            for old, (current, measured), initial in zip(contacts, observation, baselines):
                if current is None or not np.isfinite(measured).all():
                    return None, "uncertain_geometry"
                if set(current) - old.keys():
                    return None, "new_or_renewed_contact"
                if any(depth > old[name] + 1e-6 for name, depth in current.items()):
                    return None, "support_contact_increased"
                if np.any(measured < initial - 1e-6):
                    return None, "below_starting_clearance"
                active.append({name: min(depth, old[name]) for name, depth in current.items()})
            contacts = active
            trace.append(np.stack([g for _, g in observation]))
        return (contacts, trace[-1] - baselines, np.min(trace, axis=0)), None

    def summarize(status, result, layer):
        _, history, contacts, gains, min_gaps = result
        return dict(
            base_result, status=status, layers=layer, sampled_poses=len(cache),
            rejection_counts=dict(reasons), residual_support=contacts,
            gain_m=gains.tolist(), minimum_path_clearance_m=min_gaps.tolist(),
            waypoints=[
                dict(center_shift_m=(np.asarray(p)[:3] * scale[:3]).tolist(),
                     rotation_vector_rad=(np.asarray(p)[3:] * scale[3:]).tolist())
                for p in history
            ],
            goal_gain_m=goal_gain_m,
        )

    def merit(row):
        node, _, contacts, gain, _ = row
        return (float(np.min(gain) + .2 * np.sum(gain) - .00003 * sum(map(len, contacts))),
                -float(np.linalg.norm(np.asarray(node))))

    first = (zero, [], init_contacts, np.zeros_like(baselines), baselines)
    frontier = [first]
    best = first
    visited = {zero}
    for layer in range(1, max_edges + 1):
        next_rows = {}
        for node, history, active, _, old_min in frontier:
            for candidate in np.asarray(node) + increments:
                if np.any(np.abs(candidate) > bounds) or candidate[2] < -3:
                    continue
                point = tuple(candidate.tolist())
                if point in visited or point in next_rows:
                    continue
                data, refusal = edge(node, point, active)
                if refusal:
                    reasons[refusal] += 1
                    continue
                contacts, gain, edge_min = data
                row = (point, [*history, point], contacts, gain, np.minimum(old_min, edge_min))
                if not any(contacts) and np.min(gain) >= goal_gain_m:
                    return summarize("staged_departure_geometry_passed", row, layer)
                next_rows[point] = row
        if not next_rows:
            return summarize("staged_no_more_geometry_edges", best, layer)
        ranked = sorted(next_rows.values(), key=merit, reverse=True)
        if merit(ranked[0]) > merit(best):
            best = ranked[0]
        # Keep paths favoring different obstacles so a necessary detour survives.
        extremes = [max(ranked, key=lambda row: float(np.min(row[3][:, i])))
                    for i in range(len(clearances))]
        chosen = {}
        for row in [*extremes, *ranked]:
            chosen.setdefault(row[0], row)
            if len(chosen) >= beam:
                break
        frontier = list(chosen.values())
        visited.update(chosen)
    return summarize("staged_departure_budget_exhausted", best, max_edges)


def replay_departure_geometry(scene, start, half_height_m, waypoints, *, supports, clearances):
    """Recheck a nominated staged motion without pruning unfavorable poses."""
    start = np.asarray(start, dtype=float)
    if (start.shape != (4, 4) or not np.isfinite(start).all() or not clearances
            or not .02 <= half_height_m <= .25 or not 1 <= len(waypoints) <= 32):
        raise ValueError("invalid nominated departure")
    poses = [np.zeros(6)]
    for row in waypoints:
        shift = np.asarray(row["center_shift_m"], dtype=float)
        turn = np.asarray(row["rotation_vector_rad"], dtype=float)
        if (shift.shape != (3,) or turn.shape != (3,) or not np.isfinite(np.r_[shift, turn]).all()
                or np.linalg.norm(shift) > .012 or np.linalg.norm(turn) > np.deg2rad(8)):
            raise ValueError("nominated departure exceeds the staged motion bounds")
        node = np.r_[shift, turn]
        step = node - poses[-1]
        if np.linalg.norm(step[:3]) > .0006 or np.linalg.norm(step[3:]) > np.deg2rad(.4):
            raise ValueError("nominated departure has a discontinuous edge")
        poses.append(node)

    def gaps(pose):
        return np.array([measure(pose) for measure in clearances.values()], dtype=float)

    initial = _contacts(scene, start)
    baseline = gaps(start)
    result = dict(start_contacts=initial, starting_gaps_m=baseline.tolist(), motion_authorized=False)
    if initial is None or set(initial) - supports or any(d > .003 for d in initial.values()):
        return dict(result, status="staged_start_contacts_rejected")
    if not np.isfinite(baseline).all() or np.any(baseline < 0.):
        return dict(result, status="staged_start_clearance_rejected")
    active = initial
    minimum = baseline.copy()
    for edge, (a, b) in enumerate(zip(poses[:-1], poses[1:]), 1):
        for t in (.125, .25, .375, .5, .625, .75, .875, 1.):
            state = a + t * (b - a)
            p = departure_pose(start, half_height_m, state[:3], state[3:], 1.)
            found = _contacts(scene, p)
            if (found is None or set(found) - active.keys()
                    or any(depth > active[name] + 1e-6 for name, depth in found.items())):
                return dict(result, status="staged_replay_contact_rejected", edge=edge, fraction=t, contacts=found)
            active = {name: min(depth, active[name]) for name, depth in found.items()}
            distance = gaps(p)
            if not np.isfinite(distance).all() or np.any(distance < baseline - 1e-6):
                return dict(result, status="staged_replay_clearance_rejected", edge=edge, fraction=t,
                            observed_gaps_m=distance.tolist())
            minimum = np.minimum(minimum, distance)
    return dict(result, status="staged_replay_support_remaining" if active else "staged_replay_geometry_passed",
                minimum_gaps_m=minimum.tolist(), terminal_gains_m=(distance - baseline).tolist(),
                final_contacts=active)


def verify_carried_arrival(initial_palm, desired_palm, measured_palms, center_slot_m, *, window=3):
    """Check actual wrist arrival and the predicted movement of a rigid grip."""
    initial, desired, samples, center = map(lambda x: np.asarray(x, dtype=float),
                                            (initial_palm, desired_palm, measured_palms, center_slot_m))
    if (initial.shape != (4, 4) or desired.shape != (4, 4) or center.shape != (3,)
            or samples.ndim != 3 or samples.shape[1:] != (4, 4)
            or not all(np.isfinite(a).all() for a in (initial, desired, samples, center))
            or not isinstance(window, int) or not 2 <= window <= 8):
        raise ValueError("invalid wrist arrival measurements")
    if len(samples) < window:
        return dict(status="wrist_arrival_not_observed", observed_samples=len(samples))
    attachment = np.linalg.solve(initial, np.r_[center, 1.])
    expected = (desired @ attachment)[:3]
    measured = (samples[-window:] @ attachment)[:, :3]
    errors = np.linalg.norm(measured - expected, axis=1)
    wobble = np.linalg.norm(measured - measured[-1], axis=1)
    angles = Rotation.from_matrix(samples[-window:, :3, :3] @ desired[:3, :3].T).magnitude()
    max_angle = float(np.max(np.rad2deg(angles)))
    up = float(expected[2] - center[2])
    actual_up = float(measured[-1, 2] - center[2])
    arrived = (up >= .0001 and actual_up >= max(.00008, .5 * up) and np.max(errors) <= .00015
               and np.max(wobble) <= .000075 and max_angle <= .12)
    return dict(status="wrist_arrival_verified" if arrived else "wrist_arrival_not_verified",
                desired_center_shift_m=(expected - center).tolist(),
                predicted_measured_center_shift_m=(measured[-1] - center).tolist(),
                window_samples=window, max_center_error_m=float(np.max(errors)),
                max_terminal_wobble_m=float(np.max(wobble)), max_orientation_error_deg=max_angle)


def subdivide_joint_commands(start, path, factor):
    """Slow a checked short path without changing its joint-space edges."""
    start, path = np.asarray(start, dtype=float), np.asarray(path, dtype=float)
    if (start.shape != (7,) or path.ndim != 2 or path.shape[1] != 7
            or not 1 <= len(path) <= 12 or not isinstance(factor, int) or not 2 <= factor <= 4
            or not np.isfinite(start).all() or not np.isfinite(path).all()):
        raise ValueError("invalid bounded departure subdivision")
    before = np.vstack((start, path[:-1]))
    fractions = np.arange(1, factor + 1, dtype=float) / factor
    result = before[:, None, :] + fractions[None, :, None] * (path - before)[:, None, :]
    result[:, -1] = path
    return result.reshape(-1, 7)


def preserve_loaded_hold_command(measured_start, last_command, geometry_path):
    """Keep the measured steady hold offset when starting a bounded move."""
    measured, held, path = map(lambda x: np.asarray(x, dtype=float),
                               (measured_start, last_command, geometry_path))
    if (measured.shape != (7,) or held.shape != (7,) or path.ndim != 2 or path.shape[1] != 7
            or not 1 <= len(path) <= 12 or not all(np.isfinite(a).all() for a in (measured, held, path))
            or np.max(np.abs(path - measured)) > .02):
        raise ValueError("invalid geometry path or loaded hold reading")
    offset = held - measured
    if np.max(np.abs(offset)) > .002:
        raise ValueError("loaded hold tracking offset is too large")
    return path + offset, offset
