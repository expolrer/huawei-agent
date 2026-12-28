"""Payload-only righting and landing feasibility near the calibrated front stop."""

from collections import Counter
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from payload_geometry import support_only


def center_pose(center, rot, half_height):
    pose = np.eye(4)
    pose[:3, :3] = rot.as_matrix()
    pose[:3, 3] = center - rot.apply([0., 0., half_height])
    return pose


def screen_raised_grips(checker, starts, model, points, lateral):
    """Check static endpoints only; no path or motion is authorized here."""
    from contextlib import redirect_stdout
    from io import StringIO

    import mplib
    from pregrasp_check import round_approaches
    from recovery import Rejected

    pp = checker.pp
    radius = float(model.radius.max())
    seed = checker.start.copy()
    seed[checker.jaws] = np.minimum(seed[checker.jaws], radius + .010)
    mask = np.ones(len(seed), dtype=bool)
    mask[checker.indices] = False

    def ik(desired, q):
        messages = StringIO()
        with redirect_stdout(messages):
            status, solution = pp.IK(desired, q.copy(), mask, n_init_qpos=24, return_closest=True, verbose=True)
        pairs = sorted({line for line in messages.getvalue().splitlines() if line.startswith("Collision between")})
        return str(status), solution, pairs

    attempts = []
    # Enumerate the unsigned observation in both directions; each candidate
    # must close on both, even when its axial offset is positive on only one.
    specs = ((.004, -48.), (.013, -48.), (.021, -48.), (.004, -58.),
             (.013, -58.), (.021, -58.), (.013, -70.), (.021, -70.))
    for direction, pose in enumerate(starts):
        for offset, angle in specs:
            options = list(round_approaches(pose[:3, 3], pose[:3, 2], radius, model.z[-1], points,
                                            offsets=(offset,), angles=(angle,), jaw_sides=(-1.,),
                                            body_lean_deg=28.))
            item = dict(direction=direction, offset_m=offset, angle_deg=angle)
            attempts.append(item)
            if not options:
                item.update(status="candidate_not_generated")
                continue
            grip = options[0]
            basis = checker.frame[:3, :3] @ np.asarray(grip["basis"])
            pos = checker.frame[:3, :3] @ grip["grasp_xyz"] + checker.frame[:3, 3]
            goal = checker.planner._transform_pose_for_planning(checker.b.agent.build_grasp_pose(
                basis[:, 0], basis[:, 1], pos))
            checker.place(pose, seed)
            status, q, pairs = ik(mplib.Pose(p=goal.p, q=goal.q), seed)
            if status != "Success":
                item.update(status="open_ik_rejected", reason=status, collisions=pairs)
                continue
            pads = []
            for i, other in enumerate(starts):
                try:
                    pads.append(checker.pad_contact(other, q, radius))
                except Rejected as error:
                    item.update(status="closure_rejected", hypothesis=i, reason=str(error))
                    break
            if len(pads) != len(starts):
                continue
            item.update(status="static_closure_passed", landing=[])
            pp.pinocchio_model.compute_forward_kinematics(q)
            palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
            for i, (other, pad) in enumerate(zip(starts, pads)):
                closed = q.copy()
                closed[checker.jaws] = pad["jaws_m"]
                checker.place(other, closed, attach=True)
                local_palm = np.linalg.solve(checker.scene.plan_from_slot @ other, palm)
                start_rot = Rotation.from_matrix(other[:3, :3])
                axis = other[:3, 2]
                cross = np.cross(axis, [0., 0., 1.])
                sine = np.linalg.norm(cross)
                turn_axis = cross / sine if sine > 1e-8 else np.array([1., 0., 0.])
                upright = Rotation.from_rotvec(np.arctan2(sine, axis[2]) * turn_axis) * start_rot
                for yaw in (0., -28., 14., 28., -52., 52.):
                    landed = np.eye(4)
                    landed[:3, :3] = (Rotation.from_euler("z", yaw, degrees=True) * upright).as_matrix()
                    landed[:3, 3] = [np.mean(lateral), .003 + radius, .002]
                    obstacles = checker.scene.contacts(landed)
                    if obstacles:
                        item["landing"].append(dict(hypothesis=i, yaw_deg=yaw, status="payload_collision",
                                                    contacts=obstacles))
                        continue
                    desired = checker.scene.plan_from_slot @ landed @ local_palm
                    quat = Rotation.from_matrix(desired[:3, :3]).as_quat()[[3, 0, 1, 2]]
                    status, _, pairs = ik(mplib.Pose(p=desired[:3, 3], q=quat), closed)
                    item["landing"].append(dict(hypothesis=i, yaw_deg=yaw, status=status, collisions=pairs))
    return attempts


def dock_only(contacts, max_depth=.0005):
    return (len(contacts) == 1 and "feed_level_dock" in contacts[0]["obstacle"]
            and contacts[0]["depth_m"] is not None and 0. <= contacts[0]["depth_m"] <= max_depth)


def edge_pivot(foot, upright, toward, radius, tilt_deg, penetration=.00025):
    """Fixed lower rim point in the deck frame throughout a short righting turn."""
    toward = np.asarray(toward, dtype=float)
    radius_vector = radius * toward
    rim_local = upright.inv().apply(radius_vector)
    anchor = np.asarray(foot) + radius_vector - [0., 0., penetration]
    axis = np.cross([0., 0., 1.], toward)
    attitude = Rotation.from_rotvec(np.deg2rad(tilt_deg) * axis) * upright
    pose = np.eye(4)
    pose[:3, :3] = attitude.as_matrix()
    pose[:3, 3] = anchor - attitude.apply(rim_local)
    return pose


def match_deck_contact(scene, pose):
    """Bracket the catalog collision boundary; reject anything other than the deck."""
    def sample(dz):
        adjusted = pose.copy()
        adjusted[2, 3] += dz
        return adjusted, scene.contacts(adjusted)

    lo, hi = -.001, .008
    _, below = sample(lo)
    _, above = sample(hi)
    if (not below or above or any("feed_level_dock" not in c["obstacle"] for c in below)):
        return None
    for _ in range(12):
        mid = (lo + hi) / 2.
        _, contacts = sample(mid)
        if any("feed_level_dock" not in c["obstacle"] for c in contacts):
            return None
        if contacts:
            lo = mid
        else:
            hi = mid
    dz = lo - .00015
    adjusted, contacts = sample(dz)
    return (adjusted, dz) if dock_only(contacts) else None


def rim_turn(start, model):
    attitude = Rotation.from_matrix(start[:3, :3])
    up = attitude.apply([0., 0., 1.])
    cross = np.cross(up, [0., 0., 1.])
    sine = np.linalg.norm(cross)
    if sine < 1e-6:
        return None
    turn = cross * np.arctan2(sine, up[2]) / sine
    down_in_foot = -attitude.inv().apply([0., 0., 1.])
    down_in_foot[2] = 0.
    down_in_foot /= np.linalg.norm(down_in_foot)
    return attitude, turn, down_in_foot * float(model.radius[0])


def descend_to_dock(scene, pose, radius, half_width, dock_end, *, max_descent_m=.025, clearance_ok=None):
    x, y, z = pose[:3, 3]
    if not (abs(x) + radius <= half_width and radius <= y <= dock_end - radius):
        return dict(status="upright_foot_outside_support", foot_slot_m=[x, y, z])
    if not -.001 <= z <= max_descent_m:
        return dict(status="upright_foot_beyond_descent_budget", foot_slot_m=[x, y, z])
    foot = pose.copy()
    foot[2, 3] = 0.
    support = match_deck_contact(scene, foot)
    if support is None or not 0. <= z - support[0][2, 3] <= max_descent_m:
        return dict(status="no_deck_contact_below_foot")
    drops = max(1, int(np.ceil((z - support[0][2, 3]) / .0005)))
    path = []
    for drop in np.linspace(z, support[0][2, 3], drops + 1)[1:]:
        lowered = foot.copy()
        lowered[2, 3] = drop
        contacts = scene.contacts(lowered)
        if contacts and not dock_only(contacts):
            return dict(status="descent_collision", contacts=contacts, foot_height_m=float(drop))
        if clearance_ok is not None and not clearance_ok(lowered):
            return dict(status="descent_gate_margin_rejected", foot_height_m=float(drop))
        path.append(lowered)
    return dict(status="nominal_upright_support", poses=path)


def probe_fixed_rim_righting(scene, start, model, half_width, dock_end):
    """Find a short fixed-foot turn for the observed pose; geometry only."""
    initial = scene.contacts(start)
    if not support_only(initial):
        return dict(status="initial_geometry_rejected", initial=initial, trials=[])
    turn_data = rim_turn(start, model)
    if turn_data is None:
        return dict(status="no_determinate_rim_turn", initial=initial, trials=[])
    attitude, turn, rim_point = turn_data
    trials = []
    for rim_ratio, relief in product((1., .5, 0.), (0., .002, .005)):
        rim = rim_point * rim_ratio
        pivot = start[:3, 3] + attitude.apply(rim)
        active = {c["obstacle"]: c["depth_m"] for c in initial}
        row = dict(rim_ratio=rim_ratio, vertical_relief_m=relief)
        trials.append(row)
        path = []
        count = int(np.ceil(np.rad2deg(np.linalg.norm(turn))))
        for step in range(1, count + 1):
            s = step / count
            pose = np.eye(4)
            rot = Rotation.from_rotvec(s * turn) * attitude
            pose[:3, :3] = rot.as_matrix()
            pose[:3, 3] = pivot - rot.apply(rim) + [0., 0., relief * s]
            contacts = scene.contacts(pose)
            if not contact_gate(contacts, active, s < .5):
                row.update(status="turn_collision", angle_progress=s, contacts=contacts)
                break
            active = {c["obstacle"]: min(active[c["obstacle"]], c["depth_m"]) for c in contacts}
            path.append(pose)
        else:
            landing = descend_to_dock(scene, path[-1], float(model.radius.max()), half_width, dock_end)
            path.extend(landing.pop("poses", []))
            row.update(landing)
            if row["status"] == "nominal_upright_support":
                row.update(approach_poses=len(path), support_foot_slot_m=path[-1][:3, 3].tolist())
    return dict(status="sampled_payload_only", initial=initial, trials=trials, motion_authorized=False)


def mesh_clearance(scene, labels):
    """Distance from the fitted target mesh to specified geometry in the simulator audit."""
    import mplib
    from mplib.collision_detection.fcl import DistanceRequest, FCLObject, distance

    obstacles = [obstacle for name, obstacle in scene.obstacles if name in labels]
    if not obstacles:
        raise ValueError("no matching geometry for clearance check")
    request = DistanceRequest()

    def evaluate(slot_pose):
        matrix = scene.plan_from_slot @ slot_pose
        quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
        body = FCLObject(scene.label, mplib.Pose(p=matrix[:3, 3], q=quat), scene.shapes, scene.offsets)
        values = [float(distance(body, obstacle, request).min_distance) for obstacle in obstacles]
        return float(min(values)) if np.isfinite(values).all() else -np.inf

    return evaluate


def turn_gate_margin(progress_deg, margin_m):
    return float(np.clip((progress_deg - 8.) / 17., 0., 1.)) * margin_m


def turn_neighbor_margin(progress_deg):
    return .00015 + .00085 * float(np.clip((progress_deg - 2.) / 13., 0., 1.))


def turn_heading_bias(progress, total_deg, peak_deg):
    """Temporarily change the upright arc's azimuth, keeping both endpoint poses."""
    if not 0. <= progress <= 1. or not np.isfinite(peak_deg) or abs(peak_deg) > 24.:
        raise ValueError("invalid righting heading profile")
    peak = min(14. / total_deg, .30)
    finish = min(50. / total_deg, .85)
    u = float(np.clip(progress / peak if progress <= peak else (finish - progress) / (finish - peak), 0., 1.))
    return peak_deg * u * u * (3. - 2. * u)


def preview_translation_escape(scene, start, gate_gap, neighbor_gap, *, limit=900, payload_height=None,
                               clearance_priority=False, arm_step=None, arm_start=None):
    """Search a bounded translation prefix before rotating; no contact is admitted."""
    from heapq import heappop, heappush
    if (arm_step is None) != (arm_start is None):
        raise ValueError("arm-aware escape needs both the checked start joints and connector")

    step, target_gap = .001, .003
    lower, upper = (-18, -36, 0), (18, 3, 24)
    increments = tuple(d for d in product((-1, 0, 1), repeat=3) if 0 < sum(abs(v) for v in d) <= 2)
    coupled = payload_height is not None
    if clearance_priority and not coupled:
        raise ValueError("clearance-priority search needs coupled pose changes")
    if coupled:
        if not np.isfinite(payload_height) or not .055 <= payload_height <= .40:
            raise ValueError("coupled escape needs a calibrated payload height")
        half = payload_height / 2.
        up = start[:3, 2]
        center = start[:3, 3] + half * up
        pitch_axis = np.cross(up, [0., 0., 1.])
        pitch_axis /= max(float(np.linalg.norm(pitch_axis)), 1e-12)
        base_attitude = Rotation.from_matrix(start[:3, :3])
        unit_angle = np.deg2rad(1.5)
        angular_cost = .60 * half * unit_angle
        lateral_bound = 24 if clearance_priority else upper[0]
        lower, upper = (-lateral_bound, *lower[1:], -4, -6), (lateral_bound, *upper[1:], 4, 6)
        straight = tuple((*d, 0, 0) for d in increments)
        translations = ((0, 0, 0), *(d for d in increments if sum(abs(v) for v in d) == 1))
        angular = ((1, 0), (-1, 0), (0, 1), (0, -1))
        increments = straight + tuple((*d, *a) for d in translations for a in angular)
    cache = {}

    def position(key):
        delta = step * np.asarray(key[:3])
        if coupled:
            pitch, yaw = unit_angle * np.asarray(key[3:])
            attitude = Rotation.from_euler("z", yaw) * Rotation.from_rotvec(pitch * pitch_axis) * base_attitude
            return center_pose(center + delta, attitude, half)
        pose = start.copy()
        pose[:3, 3] += delta
        return pose

    def state(key):
        if key not in cache:
            pose = position(key)
            contacts = scene.contacts(pose)
            gaps = None if contacts else np.asarray([gate_gap(pose), neighbor_gap(pose)], dtype=float)
            cache[key] = gaps if gaps is not None and np.isfinite(gaps).all() and min(gaps) > 0. else None
        return cache[key]

    def priority(gaps, cost):
        deficiency = np.maximum(target_gap - gaps, 0.)
        return (cost + 8. * deficiency.max() + 2. * deficiency.sum()
                if clearance_priority else cost + 1.8 * deficiency.sum())

    origin = (0,) * len(lower)
    start_gap = state(origin)
    if start_gap is None:
        return dict(status="translation_start_not_clear")
    if arm_step is not None:
        return _search_arm_escape(position, state, priority, origin, increments, lower, upper,
                                  step, angular_cost if coupled else 0., target_gap, arm_step, arm_start, limit)
    queue = [(priority(start_gap, 0.), 0., origin)]
    costs, parent = {origin: 0.}, {}
    best, expanded = origin, 0
    while queue and expanded < limit:
        _, cost, key = heappop(queue)
        if cost != costs[key]:
            continue
        gaps = state(key)
        expanded += 1
        if min(gaps) > min(state(best)):
            best = key
        if min(gaps) >= target_gap and key != origin:
            route = []
            last = key
            while last in parent:
                route.append(position(last).tolist())
                last = parent[last]
            return dict(status="coupled_escape_clearance_found" if coupled else "translation_clearance_found",
                        waypoints=route[::-1], expansions=expanded,
                        start_gaps_m=start_gap.tolist(), end_gaps_m=gaps.tolist(),
                        offset_slot_m=(step * np.asarray(key[:3])).tolist(),
                        pitch_and_yaw_deg=(1.5 * np.asarray(key[3:])).tolist(), weighted_path_cost_m=cost)
        for delta in increments:
            nxt = tuple(a + b for a, b in zip(key, delta))
            if any(not lo <= v <= hi for v, lo, hi in zip(nxt, lower, upper)):
                continue
            new_cost = cost + step * float(np.linalg.norm(delta[:3]))
            if coupled:
                new_cost += angular_cost * float(np.linalg.norm(delta[3:]))
            if new_cost > .045 or new_cost >= costs.get(nxt, np.inf):
                continue
            new_gaps = state(nxt)
            if new_gaps is None or state(tuple((a + b) / 2. for a, b in zip(key, nxt))) is None:
                continue
            costs[nxt], parent[nxt] = new_cost, key
            heappush(queue, (priority(new_gaps, new_cost), new_cost, nxt))
    return dict(status="no_clear_coupled_escape" if coupled else "no_clear_translation_escape", expansions=expanded,
                start_gaps_m=start_gap.tolist(), best_sample_gaps_m=state(best).tolist(),
                best_offset_slot_m=(step * np.asarray(best[:3])).tolist(),
                best_pitch_and_yaw_deg=(1.5 * np.asarray(best[3:])).tolist(), search_limit_reached=bool(queue))


def _search_arm_escape(position, state, priority, origin, increments, lower, upper, step, angular_cost,
                       target_gap, arm_step, arm_start, limit):
    from collections import Counter
    from heapq import heappop, heappush

    # An invalid incoming arm edge must not veto another predecessor of the same payload pose.
    queue = [(priority(state(origin), 0.), 0., origin, origin)]
    joints, parent, tried = {}, {}, set()
    failures, failed_links = Counter(), Counter()
    best, evaluations = origin, 0

    def reconstruct(last):
        motion, arm_path = [], []
        while last in parent:
            motion.append(position(last).tolist())
            arm_path.append(joints[last].tolist())
            last = parent[last]
        return dict(waypoints=motion[::-1], entry_arm_q=arm_path[::-1])

    while queue and evaluations < limit:
        _, cost, key, previous = heappop(queue)
        if key in joints or (previous, key) in tried:
            continue
        tried.add((previous, key))
        if key == origin:
            joints[key] = np.asarray(arm_start, dtype=float).copy()
        else:
            evaluations += 1
            q, diagnostic = arm_step(position(key), joints[previous])
            if q is None:
                failures[diagnostic["status"]] += 1
                failed_links.update(diagnostic.get("collisions", []))
                continue
            joints[key] = q
            parent[key] = previous
        gaps = state(key)
        if min(gaps) > min(state(best)):
            best = key
        if min(gaps) >= target_gap and key != origin:
            return dict(status="coupled_escape_clearance_found", expansions=len(joints), arm_checks=evaluations,
                        start_gaps_m=state(origin).tolist(), end_gaps_m=gaps.tolist(),
                        offset_slot_m=(step * np.asarray(key[:3])).tolist(),
                        pitch_and_yaw_deg=(1.5 * np.asarray(key[3:])).tolist(),
                        arm_rejections=dict(failures), arm_collision_examples=failed_links.most_common(10),
                        **reconstruct(key))
        for delta in increments:
            nxt = tuple(a + b for a, b in zip(key, delta))
            if (nxt in joints or any(not lo <= v <= hi for v, lo, hi in zip(nxt, lower, upper))):
                continue
            new_cost = cost + step * float(np.linalg.norm(delta[:3]))
            new_cost += angular_cost * float(np.linalg.norm(delta[3:]))
            if new_cost > .045:
                continue
            new_gaps = state(nxt)
            if new_gaps is None or state(tuple((a + b) * .5 for a, b in zip(key, nxt))) is None:
                continue
            heappush(queue, (priority(new_gaps, new_cost), new_cost, nxt, key))
    return dict(status="no_arm_reachable_clearance_escape", expansions=len(joints), arm_checks=evaluations,
                start_gaps_m=state(origin).tolist(), best_sample_gaps_m=state(best).tolist(),
                best_offset_slot_m=(step * np.asarray(best[:3])).tolist(),
                best_pitch_and_yaw_deg=(1.5 * np.asarray(best[3:])).tolist(),
                best_verified_prefix=reconstruct(best) if best != origin else None,
                arm_rejections=dict(failures), arm_collision_examples=failed_links.most_common(10),
                search_limit_reached=bool(queue))


def carried_edge_min_gap(previous, following, payload_at, gap_at):
    """Measure clearance along the carried joint edge, not just its desired endpoints."""
    distances = [float(gap_at(payload_at(previous + t * (following - previous))))
                 for t in (0., .25, .50, .75, 1.)]
    return min(distances) if np.isfinite(distances).all() else -np.inf


def closed_escape_connector(checker, payload_start, *, neighbor_gap=None, entry_gate_gap=None,
                             preserve_neighbor=False):
    """Resolve each carried move from its actual predecessor, with the payload attached."""
    from contextlib import redirect_stdout
    from io import StringIO
    import mplib
    from carry_check import contact_depths, verify_sweep
    from recovery import Rejected

    pp, ix, world = checker.pp, checker.indices, checker.world
    start = checker.start.copy()
    checker.place(payload_start, start, attach=True)
    if contact_depths(world):
        raise Rejected("closed arm starts the clearance search in contact")
    pp.pinocchio_model.compute_forward_kinematics(start)
    frame = checker.scene.plan_from_slot
    initial_palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    relative = np.linalg.solve(frame @ payload_start, initial_palm)
    slot_from_plan = np.linalg.inv(frame)
    palm_to_payload = np.linalg.inv(relative)
    mask = np.ones(len(start), dtype=bool)
    mask[ix] = False

    def payload_at(q):
        pp.pinocchio_model.compute_forward_kinematics(q)
        actual = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
        return slot_from_plan @ actual @ palm_to_payload

    if preserve_neighbor and neighbor_gap is None:
        raise Rejected("preserving entry neighbor clearance requires a neighbor model")
    initial_neighbor = None
    if neighbor_gap is not None:
        initial_neighbor = float(neighbor_gap(payload_at(start)))
        if not np.isfinite(initial_neighbor) or initial_neighbor < .00015:
            raise Rejected("starting neighbor gap is below the 0.15 mm entry planning margin")
    initial_gate = None
    if entry_gate_gap is not None:
        initial_gate = float(entry_gate_gap(payload_at(start)))
        if not np.isfinite(initial_gate) or initial_gate <= 0.:
            raise Rejected("starting rear gate clearance unresolved")

    def connect(pose, previous):
        goal_matrix = frame @ pose @ relative
        quat = Rotation.from_matrix(goal_matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
        goal = mplib.Pose(p=goal_matrix[:3, 3], q=quat)
        diagnostic = StringIO()
        with redirect_stdout(diagnostic):
            result, q = pp.IK(goal, previous.copy(), mask, n_init_qpos=8, return_closest=True, verbose=True)
        if result != "Success":
            collisions = sorted({s for s in diagnostic.getvalue().splitlines() if s.startswith("Collision between")})
            return None, dict(status="arm_ik_rejected", collisions=collisions)
        q = np.asarray(q, dtype=float)
        if (q.shape != start.shape or not np.isfinite(q).all()
                or not np.allclose(q[mask], start[mask], rtol=0., atol=1e-6)
                or np.max(abs(q[ix] - previous[ix])) > .12):
            return None, dict(status="arm_continuity_rejected")
        pp.pinocchio_model.compute_forward_kinematics(q)
        if goal.distance(pp.pinocchio_model.get_link_pose(pp.move_group_link_id)) > .002:
            return None, dict(status="arm_pose_error")
        try:
            verify_sweep(world, previous[ix], np.array([q[ix]]), {})
        except Rejected as error:
            return None, dict(status="arm_sweep_rejected", collisions=[str(error)])
        if neighbor_gap is not None:
            minimum = carried_edge_min_gap(previous, q, payload_at, neighbor_gap)
            if minimum < .00015:
                return None, dict(status="entry_neighbor_margin_rejected")
            if preserve_neighbor:
                before = float(neighbor_gap(payload_at(previous)))
                floor = max(initial_neighbor, min(before, .001))
                if not np.isfinite(before) or minimum < floor - 1e-6:
                    return None, dict(status="entry_neighbor_clearance_decreased")
        if entry_gate_gap is not None:
            before = float(entry_gate_gap(payload_at(previous)))
            floor = max(initial_gate, min(before, .001))
            if (not np.isfinite(before)
                    or carried_edge_min_gap(previous, q, payload_at, entry_gate_gap) < floor - 1e-6):
                return None, dict(status="entry_gate_clearance_decreased")
        return q, dict(status="arm_edge_clear")

    return start, connect


def search_local_cola_unload(scene, start, model, gate_gap, neighbor_gap, arm_start, arm_step, *, keep=6):
    """Rank short six-axis unloads by gained clearance, then verify the carried arm."""
    from collections import Counter

    half = float(model.z[-1]) / 2.
    rotation = Rotation.from_matrix(start[:3, :3])
    axis = start[:3, 2]
    pitch = np.cross(axis, [0., 0., 1.])
    if np.linalg.norm(pitch) < 1e-6:
        return dict(status="local_unload_needs_tilted_payload", candidates=[])
    pitch /= np.linalg.norm(pitch)
    center = start[:3, 3] + half * axis
    rows = []
    best = None
    checked = 0
    baseline = np.array([gate_gap(start), neighbor_gap(start)], dtype=float)
    if scene.contacts(start) or not np.isfinite(baseline).all() or min(baseline) <= 0.:
        return dict(status="local_unload_start_unresolved", candidates=[])
    rotations = list(product((-.55, 0., .55), repeat=3))
    rotations += [tuple(sign * .90 if i == j else 0. for i in range(3)) for j in range(3) for sign in (-1, 1)]
    basis = np.array([pitch, [0., 0., 1.], axis])
    moves = tuple(np.array(v) * .001 for v in product(
        (-2.5, -1.5, -.75, 0., .75, 1.5, 2.5), (-2.4, -1.5, -.75, 0., .75), (0., .8, 1.6, 2.4, 3.2)))
    for angles in rotations:
        vector = np.deg2rad(np.asarray(angles) @ basis)
        if np.linalg.norm(vector) > np.deg2rad(1.):
            continue
        attitude = Rotation.from_rotvec(vector) * rotation
        for offset in moves:
            pose = center_pose(center + offset, attitude, half)
            if np.linalg.norm(pose[:3, 3] - start[:3, 3]) > .0033:
                continue
            gaps = np.array([gate_gap(pose), neighbor_gap(pose)])
            checked += 1
            if not np.isfinite(gaps).all() or np.any(gaps < baseline - 1e-6) or scene.contacts(pose):
                continue
            gains = gaps - baseline
            row = dict(center_shift_slot_m=offset.tolist(), pitch_yaw_roll_deg=list(angles),
                       nominal_end_gaps_m=gaps.tolist(), nominal_gains_m=gains.tolist())
            merit = gains[1] + .55 * gains[0]
            if best is None or merit > best[0]:
                best = merit, row
            if gains[1] >= .00012:
                rows.append((merit, row, offset, vector))

    failures = Counter()
    candidates = []
    for _, row, offset, vector in sorted(rows, key=lambda item: -item[0])[:90]:
        q = arm_start
        arm_path = []
        for fraction in np.linspace(.125, 1., 8):
            pose = center_pose(center + fraction * offset, Rotation.from_rotvec(fraction * vector) * rotation, half)
            if (np.linalg.norm(pose[:3, 3] - start[:3, 3]) > .0033 or scene.contacts(pose)
                    or gate_gap(pose) < baseline[0] - 1e-6 or neighbor_gap(pose) < baseline[1] - 1e-6):
                failures["payload_edge"] += 1
                break
            q, evidence = arm_step(pose, q)
            if q is None:
                failures[evidence["status"]] += 1
                break
            arm_path.append(q.tolist())
        if len(arm_path) == 8:
            candidates.append(dict(**row, entry_arm_q=arm_path))
            if len(candidates) == keep:
                break
    return dict(status="local_unload_candidates_found" if candidates else "no_arm_verified_local_unload",
                start_gaps_m=baseline.tolist(), endpoint_checks=checked, endpoint_candidates=len(rows),
                best_static_endpoint=None if best is None else best[1], arm_rejections=dict(failures),
                candidates=candidates)


def probe_mobile_rim_righting(scene, start, model, half_width, dock_end, *, beam_size=26,
                             max_descent_m=.025, gate_gap=None, gate_margin_m=.0015, neighbor_gap=None,
                             fine_start=False, entry_steps=0, heading_peak_deg=0.):
    """Find a connected short turn with a sliding pivot, without sending arm commands."""
    initial = scene.contacts(start)
    turn_data = rim_turn(start, model)
    if initial or turn_data is None:
        return dict(status="start_requires_separate_contact_check", initial=initial, motion_authorized=False)
    attitude, turn, rim = turn_data
    pivot = start[:3, 3] + attitude.apply(rim)
    radius = float(model.radius.max())
    axial = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
             (0, 0, 1), (0, 0, -1)]
    total_turn_deg = float(np.rad2deg(np.linalg.norm(turn)))
    step_m = .0005 if fine_start else .002
    fine_angle = min(12., total_turn_deg) if fine_start else 0.
    axes_per_step = [d for d in product((-1, 0, 1), repeat=3) if sum(abs(v) for v in d) <= 2]
    scale = round(.002 / step_m)
    broad = [tuple(scale * v for v in d) for d in axial]
    if fine_start:
        broad += axial[1:]
    limits = np.asarray([.032, .032, .024]) / step_m
    lower_z = int(np.ceil(-.016 / step_m))
    if not 0 <= entry_steps <= 4 or (entry_steps and not fine_start):
        raise ValueError("translation-only entry is limited to four fine steps")
    stops = np.r_[np.zeros(entry_steps), np.linspace(0., fine_angle, int(np.ceil(fine_angle / .4)) + 1),
                  np.linspace(fine_angle, total_turn_deg, int(np.ceil((total_turn_deg - fine_angle) / 2.)) + 1)[1:]]

    def margin_failure(pose, progress):
        margin = turn_gate_margin(total_turn_deg * progress, gate_margin_m)
        if gate_gap is not None and margin > 0. and gate_gap(pose) < margin:
            return "gate_clearance_margin"
        if neighbor_gap is not None and neighbor_gap(pose) < turn_neighbor_margin(total_turn_deg * progress):
            return "neighbor_clearance_margin"
        return None

    def base(progress):
        pose = np.eye(4)
        yaw = turn_heading_bias(progress, total_turn_deg, heading_peak_deg)
        rot = Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_rotvec(progress * turn) * attitude
        pose[:3, :3] = rot.as_matrix()
        pose[:3, 3] = pivot - rot.apply(rim)
        return pose

    def shift(pose, index):
        moved = pose.copy()
        moved[:3, 3] += step_m * np.asarray(index)
        return moved

    terminal = base(1.)
    blocked = Counter()
    states = {(0, 0, 0): (0., [])}
    for prev_deg, deg in zip(stops, stops[1:]):
        entry = deg == 0.
        mid_progress = (prev_deg + deg) / (2. * total_turn_deg)
        progress = deg / total_turn_deg
        midway, endpoint = base(mid_progress), base(progress)
        increments = axes_per_step if deg <= fine_angle else broad
        next_states = {}
        rejected_ends = set()
        for key, (dist, path) in states.items():
            for delta in increments:
                if entry and delta[2] < 0:
                    continue
                idx = tuple(a + b for a, b in zip(key, delta))
                if (abs(idx[0]) > limits[0] or abs(idx[1]) > limits[1]
                        or not lower_z <= idx[2] <= limits[2] or idx in rejected_ends):
                    continue
                cost = dist + step_m * np.sqrt(sum(d * d for d in delta))
                if entry and cost > .002 + 1e-9:
                    continue
                if idx in next_states and next_states[idx][0] <= cost:
                    continue
                end_pose = shift(endpoint, idx)
                contacts = scene.contacts(end_pose)
                if contacts:
                    rejected_ends.add(idx)
                    blocked.update(c["obstacle"] for c in contacts)
                    continue
                margin = margin_failure(end_pose, progress)
                if margin:
                    rejected_ends.add(idx)
                    blocked[margin] += 1
                    continue
                mid_pose = shift(midway, [(a + b) / 2. for a, b in zip(key, idx)])
                contacts = scene.contacts(mid_pose)
                if contacts:
                    blocked.update(c["obstacle"] for c in contacts)
                    continue
                margin = margin_failure(mid_pose, mid_progress)
                if margin:
                    blocked[margin] += 1
                    continue
                next_states[idx] = (cost, [*path, end_pose])
        if not next_states:
            return dict(status="no_connected_turn_in_search", angle_reached_deg=float(prev_deg),
                initial_grid_m=step_m, fine_start_deg=fine_angle,
                entry_translation_steps=entry_steps,
                heading_peak_deg=heading_peak_deg,
                blocking_samples=blocked.most_common(8), motion_authorized=False)

        def score(idx):
            x, y, z = shift(terminal, idx)[:3, 3]
            out = (max(0., abs(x) + radius - half_width)
                   + max(0., radius - y, y + radius - dock_end)
                   + max(0., -z, z - max_descent_m))
            return next_states[idx][0] + 1.5 * progress * out

        ranked = sorted(next_states, key=score)
        # Keep useful detours from being pruned by many adjacent offsets.
        extremes = [min(ranked, key=lambda k: sign * k[i]) for i in range(3) for sign in (-1, 1)]
        keep = dict.fromkeys([*extremes, *ranked[:beam_size]])
        states = {idx: next_states[idx] for idx in keep}

    failed_landings = Counter()
    def landing_cost(idx):
        return score(idx) + max(0., states[idx][1][-1][2, 3])

    for idx in sorted(states, key=landing_cost):
        cost, path = states[idx]
        hover_z = float(path[-1][2, 3])
        landing = descend_to_dock(scene, path[-1], radius, half_width, dock_end,
                                  max_descent_m=max_descent_m,
                                  clearance_ok=lambda pose: margin_failure(pose, 1.) is None)
        if landing["status"] == "nominal_upright_support":
            path.extend(landing["poses"])
            return dict(status="nominal_upright_support", origin_shift_m=(step_m * np.asarray(idx)).tolist(),
                        pivot_path_m=cost, support_foot_slot_m=path[-1][:3, 3].tolist(),
                        controlled_descent_m=hover_z - float(path[-1][2, 3]),
                        planned_gate_margin_m=gate_margin_m if gate_gap is not None else None,
                        planned_neighbor_margin_m=turn_neighbor_margin(15.) if neighbor_gap is not None else None,
                        initial_grid_m=step_m, fine_start_deg=fine_angle,
                        entry_translation_steps=entry_steps,
                        heading_peak_deg=heading_peak_deg,
                        waypoints=[p.tolist() for p in path], blocking_samples=blocked.most_common(8),
                        motion_authorized=False)
        failed_landings[landing["status"]] += 1
    return dict(status="turn_completed_without_dock_candidate", failed_landings=dict(failed_landings),
                initial_grid_m=step_m, fine_start_deg=fine_angle,
                entry_translation_steps=entry_steps,
                heading_peak_deg=heading_peak_deg,
                final_feet_slot_m=[p[-1][:3, 3].tolist() for _, p in states.values()],
                blocking_samples=blocked.most_common(8), motion_authorized=False)


def check_mobile_rim_arm(checker, payload_start, route, *, gate_gap=None, neighbor_gap=None, timing_sweep=False):
    """Check the attached arm to a hover, leaving release for a separate gate."""
    from contextlib import redirect_stdout
    from io import StringIO
    import mplib
    from carry_check import contact_depths, smooth_carry_timing
    from recovery import Rejected

    if route["status"] != "nominal_upright_support":
        return dict(status="no_payload_route", motion_authorized=False)
    pp, world, indices = checker.pp, checker.world, checker.indices
    q = checker.start.copy()
    checker.place(payload_start, q, attach=True)
    try:
        initial = contact_depths(world)
    except Rejected as error:
        return dict(status="arm_start_rejected", reason=str(error), motion_authorized=False)
    if initial:
        return dict(status="arm_start_rejected", pairs=[list(pair) for pair in initial],
                    motion_authorized=False)
    pp.pinocchio_model.compute_forward_kinematics(q)
    palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    plan_from_slot = checker.scene.plan_from_slot
    palm_in_object = np.linalg.solve(plan_from_slot @ payload_start, palm)
    start_joints = q[indices].copy()
    mask = np.ones(q.shape, dtype=bool)
    mask[indices] = False
    nodes = []
    max_ik_translation_error = 0.
    prefix_q = route.get("entry_arm_q", [])
    for idx, pose in enumerate(np.asarray(route["waypoints"])):
        if pose[2, 2] > .99999 and pose[2, 3] < .002:
            break
        desired = plan_from_slot @ pose @ palm_in_object
        quat = Rotation.from_matrix(desired[:3, :3]).as_quat()[[3, 0, 1, 2]]
        goal = mplib.Pose(p=desired[:3, 3], q=quat)
        diagnostic = StringIO()
        if idx < len(prefix_q):
            result, next_q = "Success", np.asarray(prefix_q[idx], dtype=float)
        else:
            with redirect_stdout(diagnostic):
                result, next_q = pp.IK(goal, q.copy(), mask, n_init_qpos=12, return_closest=True, verbose=True)
        if (result != "Success" or np.shape(next_q) != q.shape or not np.isfinite(next_q).all()
                or not np.allclose(next_q[mask], q[mask], rtol=0., atol=1e-6)
                or np.max(abs(next_q[indices] - q[indices])) > .12):
            collisions = sorted({line for line in diagnostic.getvalue().splitlines()
                                 if line.startswith("Collision between")})
            return dict(status="arm_ik_rejected", reason=str(result), at_waypoint=idx,
                        sampled_collisions=collisions, payload_pose_slot=pose.tolist(), motion_authorized=False)
        next_q = np.asarray(next_q, dtype=float)
        pp.pinocchio_model.compute_forward_kinematics(next_q)
        reached = pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
        max_ik_translation_error = max(max_ik_translation_error, float(np.linalg.norm(
            reached.to_transformation_matrix()[:3, 3] - desired[:3, 3])))
        if goal.distance(reached) > .002:
            return dict(status="arm_ik_pose_error", at_waypoint=idx, motion_authorized=False)
        nodes.append(next_q[indices].copy())
        q = next_q
    if not nodes:
        return dict(status="arm_hover_not_reached", motion_authorized=False)
    timing_audits = []

    def audit(path, method):
        result = _audit_mobile_rim_timing(checker, payload_start, palm_in_object, start_joints, path,
                                          gate_gap, neighbor_gap)
        timing_audits.append(dict(method=method, arm_steps=len(path), **result))
        return result["reason"] is None

    try:
        path = smooth_carry_timing(nodes, start_joints, checker.b.control_timestep,
                                  720 if timing_sweep else 340, accept_path=audit if timing_sweep else None)
    except Rejected as error:
        return dict(status="arm_sweep_rejected" if timing_audits else "arm_timing_rejected",
                    reason=timing_audits[-1]["reason"] if timing_audits else str(error),
                    max_ik_translation_error_m=max_ik_translation_error, timing_audits=timing_audits,
                    motion_authorized=False)
    if not timing_sweep:
        audit(path, "first_feasible_timing")
    chosen = timing_audits[-1]
    if chosen["reason"] is not None:
        return dict(status="arm_sweep_rejected", max_ik_translation_error_m=max_ik_translation_error,
                    motion_authorized=False, **chosen)
    return dict(status="arm_hover_preview_verified", ik_waypoints=len(nodes),
                max_ik_translation_error_m=max_ik_translation_error, timing_audits=timing_audits,
                motion_authorized=False, arm_hover_path=path.tolist(), **chosen)


def _audit_mobile_rim_timing(checker, payload_start, palm_in_object, start_joints, path,
                             gate_gap, neighbor_gap):
    from carry_check import verify_sweep
    from recovery import Rejected

    samples = None
    contact_error = None
    pp, world, indices = checker.pp, checker.world, checker.indices
    try:
        samples = verify_sweep(world, start_joints, path, {})
    except Rejected as error:
        contact_error = str(error)
    gap_report = {}
    if gate_gap is not None or neighbor_gap is not None:
        initial_tilt = float(np.rad2deg(np.arccos(np.clip(payload_start[2, 2], -1., 1.))))
        slot_from_plan = np.linalg.inv(checker.scene.plan_from_slot)
        object_from_palm_inv = np.linalg.inv(palm_in_object)
        q = checker.start.copy()
        mid = .5 * (np.vstack((start_joints, path[:-1])) + path)
        gap_samples = dict(gate=[], neighbor=[])
        for i, arm in enumerate(np.stack((mid, path), axis=1).reshape(-1, len(indices))):
            q[indices] = arm
            pp.pinocchio_model.compute_forward_kinematics(q)
            actual_palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
            fitted = slot_from_plan @ actual_palm @ object_from_palm_inv
            tilt = float(np.rad2deg(np.arccos(np.clip(fitted[2, 2], -1., 1.))))
            for label, check in (("gate", gate_gap), ("neighbor", neighbor_gap)):
                if check is not None:
                    value = check(fitted)
                    gap_samples[label].append((i, initial_tilt - tilt, value if np.isfinite(value) else None))
        for label, angle in (("gate", 25.), ("neighbor", 15.)):
            records = gap_samples[label]
            if not records:
                continue
            valid = [t for t in records if t[2] is not None]
            late = [t for t in valid if t[1] >= angle]
            gap_report[f"{label}_gap_samples"] = len(records)
            gap_report[f"nonfinite_{label}_samples"] = len(records) - len(valid)
            gap_report[f"min_{label}_sample"] = min(valid, key=lambda t: t[2], default=None)
            gap_report[f"min_{label}_sample_after_{int(angle)}deg"] = min(late, key=lambda t: t[2], default=None)
            if contact_error is None and (len(valid) != len(records) or not late
                    or min(t[2] for t in late) < (.001 if label == "gate" else .0007)
                    or (label == "neighbor" and min(t[2] for t in valid) < .0001)):
                contact_error = f"retimed {label} clearance below preview margin"
    return dict(reason=contact_error, collision_samples=samples, **gap_report)


def screen_supported_turn(checker, start, model, lateral, archive, hypothesis):
    """Screen shelf and attached-hand geometry, without simulating contact forces."""
    from contextlib import redirect_stdout
    from io import StringIO

    import mplib
    from recovery import Rejected

    approach = archive.get("approach") or {}
    predicted = approach.get("predicted_extraction") or {}
    if (archive.get("status") != "shared_dry_run_validated"
            or predicted.get("status") != "extraction_path_validated"
            or not np.allclose(archive["hypotheses"][hypothesis]["slot_pose"], start, atol=.001, rtol=0)):
        raise Rejected("supported turn requires the matching two-hypothesis archived closure")
    pad = next((row["bilateral_pad_evidence"] for row in predicted["pose_checks"]
                if row["hypothesis"] == hypothesis and row.get("bilateral_pad_evidence")), None)
    full = np.asarray(approach["insertion"]["terminal_q"], dtype=float).copy()
    if pad is None or full.shape != checker.start.shape or not np.isfinite(full).all():
        raise Rejected("no valid archived bilateral closure for supported turn")
    full[checker.jaws] = pad["jaws_m"]
    checker.place(start, full, attach=True)
    pp = checker.pp
    pp.pinocchio_model.compute_forward_kinematics(full)
    palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    palm_in_object = np.linalg.solve(checker.scene.plan_from_slot @ start, palm)
    mask = np.ones(len(full), dtype=bool)
    mask[checker.indices] = False
    axis = start[:3, 2]
    turn = np.cross(axis, [0., 0., 1.])
    sine = np.linalg.norm(turn)
    if sine < 1e-6:
        raise Rejected("supported-turn screen expects a tilted object")
    upright = Rotation.from_rotvec(turn * (np.arctan2(sine, axis[2]) / sine)) * Rotation.from_matrix(start[:3, :3])
    foot = [float(np.mean(lateral)), .003 + float(model.radius.max()), 0.]
    # Match the measured bottom ring rather than the cylinder's maximum radius.
    radius = float(model.radius[0])
    acm = checker.world.get_allowed_collision_matrix()
    trials = []
    for yaw, toward in product((0., 14., 28.), ([0., -1., 0.], [-1., 0., 0.], [1., 0., 0.])):
        rotation = Rotation.from_euler("z", yaw, degrees=True) * upright
        row = dict(yaw_deg=yaw, tilt_toward_slot=toward, samples=[])
        trials.append(row)
        q = full.copy()
        corrections = {}
        for tilt, gap in ((8., .00225), (8., 0.), (6., 0.), (4., 0.), (2., 0.), (0., 0.)):
            if tilt not in corrections:
                nominal = edge_pivot(foot, rotation, toward, radius, tilt)
                corrections[tilt] = match_deck_contact(checker.scene, nominal)
            contact_pose = corrections[tilt]
            if contact_pose is None:
                row["samples"].append(dict(tilt_deg=tilt, gap_m=gap, status="deck_boundary_unresolved"))
                break
            pose, dz = contact_pose
            pose = pose.copy()
            pose[2, 3] += gap
            contacts = checker.scene.contacts(pose)
            step = dict(tilt_deg=tilt, gap_m=gap, contacts=contacts, collision_deck_adjustment_m=dz)
            row["samples"].append(step)
            if (gap and contacts) or (not gap and not dock_only(contacts)):
                step["status"] = "support_geometry_rejected"
                break
            desired = checker.scene.plan_from_slot @ pose @ palm_in_object
            quat = Rotation.from_matrix(desired[:3, :3]).as_quat()[[3, 0, 1, 2]]
            pair = (checker.label, contacts[0]["obstacle"]) if contacts else None
            messages = StringIO()
            if pair:
                acm.set_entry(*pair, True)
            try:
                with redirect_stdout(messages):
                    status, sol = pp.IK(mplib.Pose(p=desired[:3, 3], q=quat), q.copy(), mask,
                                        n_init_qpos=20, return_closest=True, verbose=True)
            finally:
                if pair:
                    acm.set_entry(*pair, False)
            step["status"] = str(status)
            if status != "Success":
                step["collisions"] = sorted({s for s in messages.getvalue().splitlines()
                                              if s.startswith("Collision between")})
                break
            q = sol
        row["passed"] = len(row["samples"]) == 6 and all(s["status"] == "Success" for s in row["samples"])
    return trials


def pose_sweep(a, b, stride=.005, angle_step=np.deg2rad(3.)):
    c0, r0 = a
    c1, r1 = b
    vector = (r1 * r0.inv()).as_rotvec()
    n = max(1, int(np.ceil(np.linalg.norm(c1 - c0) / stride)),
            int(np.ceil(np.linalg.norm(vector) / angle_step)))
    for t in np.arange(1, n + 1, dtype=float) / n:
        yield c0 + t * (c1 - c0), Rotation.from_rotvec(t * vector) * r0


def contact_gate(contacts, active, leaving):
    for c in contacts:
        other, depth = c["obstacle"], c["depth_m"]
        if depth is None or not leaving or other not in active or depth > active[other] + .0001:
            return False
    return True


def check_separating_step(scene, pose, delta, neighbor, *, step_m=.0005, overlap_bound_m=.0005):
    """Allow one named shallow modeled overlap to exit, never to deepen."""
    if not 0. < overlap_bound_m <= .0015:
        raise ValueError("separating preview exceeds the bounded starting pose uncertainty")
    initial = scene.contacts(pose)
    blocked = [c for c in initial if not (support_only([c]) or
               (c["obstacle"] == neighbor and c["depth_m"] is not None and c["depth_m"] <= overlap_bound_m))]
    if blocked:
        return dict(status="initial_overlap_rejected", contacts=blocked)
    active = {c["obstacle"]: c["depth_m"] for c in initial}
    count = max(2, int(np.ceil(np.linalg.norm(delta) / step_m)))
    first_separation = None
    for i in range(1, count + 1):
        candidate = pose.copy()
        candidate[:3, 3] += delta * i / count
        contacts = scene.contacts(candidate)
        bad = [c for c in contacts if (c["obstacle"] not in active or c["depth_m"] is None
               or c["depth_m"] > active[c["obstacle"]] + (1e-6 if c["obstacle"] == neighbor else .0001)
               or i >= count / 2)]
        if bad:
            return dict(status="separating_step_rejected", checked_step=i, offset_slot_m=(delta*i/count).tolist(),
                        contacts=bad, initial=initial)
        active = {c["obstacle"]: min(active[c["obstacle"]], c["depth_m"]) for c in contacts}
        if first_separation is None and neighbor not in active:
            first_separation = float(np.linalg.norm(delta) * i / count)
    return dict(status="payload_step_clear", initial=initial, samples=count,
                neighbor_cleared_after_m=first_separation,
                route=dict(status="geometry_path_found",
                           waypoints=[dict(phase="separating_step", payload_pose_slot=candidate.tolist())]))


def preview_held_departure(checker, model, poses, neighbor, *, overlap_bound_m=.0005):
    """Check one joint path against all supplied closed-grasp hypotheses."""
    from carry_check import contact_depths, verify_sweep
    from recovery import Rejected

    if len(poses) < 2:
        return dict(status="separating_step_not_checked", reason="need independent closed-grasp estimates")
    full = checker.start.copy()
    start = full[checker.indices]
    strict = {tuple(sorted((checker.label, neighbor)))}
    trials = []
    # Change the mix of in-lane and upward motion, not the total 6 mm bound.
    directions = ((0., 0., 1.), (-.5, 0., 1.), (0., .5, 1.), (-.5, .5, 1.), (-.85, 0., 1.),
                  (-1.35, 0., 1.), (-1.70, 0., 1.), (-2.10, 0., 1.))
    for vector in directions:
        delta = .006 * np.asarray(vector) / np.linalg.norm(vector)
        payloads = [check_separating_step(checker.scene, p, delta, neighbor, overlap_bound_m=overlap_bound_m)
                    for p in poses]
        trial = dict(offset_slot_m=delta.tolist(), payload_checks=payloads)
        trials.append(trial)
        if any(r["status"] != "payload_step_clear" for r in payloads):
            trial["status"] = "payload_rejected"
            continue
        arm = check_attached_righting(checker, poses[0], model, payloads[0]["route"], full,
                                      leaving_neighbor=neighbor)
        trial["arm"] = {k: v for k, v in arm.items() if k != "arm_paths"}
        if arm["status"] != "arm_hover_preview_verified":
            trial["status"] = "arm_rejected"
            continue
        path = np.asarray(arm["arm_paths"][0])
        for i, pose in enumerate(poses[1:], 1):
            try:
                checker.place(pose, full, attach=True)
                initial = contact_depths(checker.world)
                permitted = {tuple(sorted((checker.label, c["obstacle"]))): c["depth_m"]
                             for c in payloads[i]["initial"]}
                for pair, depth in initial.items():
                    if pair not in permitted or depth > permitted[pair] + (1e-6 if pair in strict else .0001):
                        raise Rejected(f"additional starting contact {pair} ({depth:.6f} m)")
                verify_sweep(checker.world, start, path, initial, strict_departures=strict)
            except Rejected as error:
                trial.update(status="arm_hypothesis_rejected", failed_hypothesis=i, detail=str(error))
                break
        else:
            trial["status"] = "separating_step_verified"
            return dict(status=trial["status"], trials=trials,
                        arm_path=np.vstack((start, path)).tolist(), checked_hypotheses=len(poses),
                        modeled_start_overlap_bound_m=overlap_bound_m)
    return dict(status="no_verified_separating_step", trials=trials,
                modeled_start_overlap_bound_m=overlap_bound_m)


def continuous_turn_commands(previous, measured, nominal, dt):
    """Start at the preceding joint command, not at a new measured setpoint."""
    from recovery import Rejected

    previous, measured, nominal = map(lambda x: np.asarray(x, dtype=float), (previous, measured, nominal))
    if (previous.shape != (7,) or measured.shape != (7,) or nominal.ndim != 2 or nominal.shape[1] != 7
            or len(nominal) < 2 or not np.isfinite(dt) or dt <= 0.
            or not all(np.isfinite(x).all() for x in (previous, measured, nominal))):
        raise ValueError("malformed supported-turn joint commands")
    delta = previous - measured
    if np.max(abs(delta)) > .006:
        raise Rejected("preceding joint command is too far from the measured turn start")
    t = np.arange(1, len(nominal) + 1) / len(nominal)
    remaining = 1. - t**3 * (10. - 15. * t + 6. * t**2)
    commands = np.vstack((previous, nominal + remaining[:, None] * delta))
    padded = np.vstack((commands[0], commands, commands[-1]))
    speed = float(np.max(abs(np.diff(padded, axis=0))) / dt)
    accel = float(np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2)
    if speed > .9 or accel > 2.5:
        raise Rejected(f"continuous joint handoff exceeded motion bounds ({speed:.3f}, {accel:.3f})")
    return commands, dict(peak_velocity_rad_s=speed, peak_acceleration_rad_s2=accel,
                          prior_command_to_measured_max_rad=float(np.max(abs(delta))))


def audit_supported_turn_variants(checker, model, path, hypotheses, guide, anchor):
    """Check one executed-joint candidate, without refitting the path per hypothesis."""
    from carry_check import contact_depths, verify_sweep
    from recovery import Rejected

    full = checker.start.copy()
    start = full[checker.indices]
    path = np.asarray(path, dtype=float)
    support_pair = {tuple(sorted((checker.label, guide)))} if guide is not None else set()
    rows = []
    for label, pose in hypotheses:
        pose = np.asarray(pose, dtype=float)
        first = checker.scene.contacts(pose)
        result = dict(hypothesis=label, initial_payload_contacts=first)
        if anchor is not None:
            local = (np.asarray(anchor) - pose[:3, 3]) @ pose[:3, :3]
            result["anchor_surface_error_m"] = float(model.residual(np.array([[local[2], np.linalg.norm(local[:2])]]))[0])
        rows.append(result)
        if not support_only(first):
            result["status"] = "payload_starts_in_non_support_contact"
            continue
        permitted = {tuple(sorted((checker.label, c["obstacle"]))): c["depth_m"] for c in first}
        checker.place(pose, full, attach=True)
        try:
            contacts = contact_depths(checker.world)
            extra = [dict(pair=p, depth_m=d) for p, d in contacts.items()
                     if p not in permitted or d > permitted[p] + .0001]
            if extra:
                result.update(status="arm_starts_in_contact", contacts=extra)
                continue
            samples = verify_sweep(checker.world, start, path, contacts, persistent_support=support_pair)
        except Rejected as error:
            result.update(status="same_joint_turn_rejected", reason=str(error))
        else:
            result.update(status="same_joint_turn_clear", swept_samples=samples)
    clear = bool(rows and all(row["status"] == "same_joint_turn_clear" for row in rows))
    return dict(status="same_turn_checked_across_poses" if clear else "same_turn_not_robust",
                hypotheses=rows, motion_authorized=False)


def nearby_dock_landings(scene, model, fixtures, original_xy, *, limit=12):
    """Find upright hover points over a fully supported footprint on the unchanged dock."""
    from finger_support import top_faces

    original = np.asarray(original_xy, dtype=float)
    if original.shape != (2,) or not np.isfinite(original).all():
        return []
    radius = float(model.radius[0])
    if not np.isfinite(radius) or radius <= 0.:
        return []
    offsets = [(x, y) for x, y in product(np.arange(-.018, .019, .006), np.arange(-.018, .037, .006))
               if np.hypot(x, y) <= .036]
    offsets.sort(key=lambda xy: (np.linalg.norm(xy), abs(xy[0]), xy[0], xy[1]))
    candidates = []
    for name, top, basis, half in top_faces(fixtures, ("feed_level_dock_",)):
        if not np.allclose(basis[:, 2], [0., 0., 1.], atol=1e-3) or abs(float(top[2])) > .008:
            continue
        for xy in (original + offset for offset in offsets):
            origin = np.r_[xy, top[2]]
            if np.any(np.abs((origin - top) @ basis[:, :2]) + radius + .002 > half):
                continue
            pose = np.eye(4)
            pose[:3, 3] = origin
            contact = match_deck_contact(scene, pose)
            if contact is None:
                continue
            terminal = contact[0].copy()
            terminal[2, 3] += .002
            if scene.contacts(terminal):
                continue
            candidates.append(dict(support=name, xyz_slot_m=terminal[:3, 3].tolist(),
                                   offset_from_original_m=(xy - original).tolist()))
    candidates.sort(key=lambda row: np.linalg.norm(row["offset_from_original_m"]))
    return candidates[:limit]


def rim_contact_band(model, tilt):
    """The lowest ring depends on lean; a beveled can need not sit on its lowest CAD slice."""
    a = np.deg2rad(tilt)
    z, r = np.asarray(model.z), np.asarray(model.radius)
    index = int(np.argmin(z * np.cos(a) - r * np.sin(a)))
    margin = r[index] * np.cos(a) - (z[-1] - z[index]) * np.sin(a)
    return float(r[index]), float(z[index]), float(margin)


def rim_landing_hover(scene, model, landing, attitude, lean):
    """Bracket the actual dock under the rim, preserving a gravity-restoring lean."""
    tilt, heading = lean
    if not np.isfinite(lean).all() or not 0. < tilt <= 10. or not 0. <= heading < 360.:
        raise ValueError("rim landing needs a bounded lean and heading")
    radius, rim_z, margin = rim_contact_band(model, tilt)
    if margin < .003:
        raise ValueError("rim landing must leave gravity-restoring margin even at the catalog top")
    direction = [np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading)), 0.]
    pose = edge_pivot(np.asarray(landing) - [0., 0., .002], attitude, direction, radius, tilt, penetration=0.)
    pose[0:2, 3] -= rim_z * pose[0:2, 2]
    support = match_deck_contact(scene, pose)
    if support is None:
        return None
    hover = support[0].copy()
    hover[2, 3] += .002
    return None if scene.contacts(hover) else hover


def sweep_open_jaws(checker, payload, closed, *, end_jaw=.045):
    """Check a stationary object while the jaws separate; never execute release here."""
    from carry_check import FINGERS, contact_depths
    from recovery import Rejected

    if not np.isfinite(closed).all() or not np.all((0. <= closed[checker.jaws]) & (closed[checker.jaws] < end_jaw)):
        return dict(status="invalid_closed_jaws")
    permitted = {tuple(sorted((checker.label, finger))) for finger in FINGERS}
    checker.place(payload, closed, attach=False)
    try:
        initial = contact_depths(checker.world)
        if any(pair not in permitted or depth > .003 for pair, depth in initial.items()):
            return dict(status="opening_start_rejected", contacts=[list(pair) for pair in initial],
                        contact_depths_m=[dict(pair=list(pair), depth_m=depth) for pair, depth in initial.items()])
        previous = initial
        step_q = closed.copy()
        for i, t in enumerate(np.linspace(0., 1., 31)[1:], start=1):
            step_q[checker.jaws] = (1. - t) * closed[checker.jaws] + t * end_jaw
            checker.pp.robot.set_qpos(step_q, True)
            checker.world.set_qpos_all(step_q[checker.indices])
            current = contact_depths(checker.world)
            if any(pair not in previous or d > previous[pair] + .0001 for pair, d in current.items()):
                return dict(status="opening_contact_rejected", sample=i, fraction=float(t),
                            contacts=[list(pair) for pair in current],
                            contact_depths_m=[dict(pair=list(pair), depth_m=depth) for pair, depth in current.items()])
            previous = {p: min(d, previous[p]) for p, d in current.items()}
        if previous:
            return dict(status="opening_did_not_clear", contacts=[list(pair) for pair in previous])
    except Rejected as error:
        return dict(status="opening_contact_unresolved", reason=str(error))
    return dict(status="opening_clear", samples=31, target_jaws_m=[end_jaw, end_jaw],
                initial_finger_contacts=[dict(pair=list(pair), depth_m=depth) for pair, depth in initial.items()])


def screen_dock_opening(checker, model, nominal, hypotheses, landing_rows, lateral, home_depth):
    """Measure the lowest screened static jaw opening above the real dock."""
    from contextlib import redirect_stdout
    from io import StringIO
    import mplib

    candidate_stops = landing_rows[:4]
    reference = inspect_righting(checker.scene, model, nominal, lateral, home_depth, [0., 0., .006],
                                 turn_site_shift=(-.010, -.070, .012), aisle_first=True,
                                 egress_yaw=14., return_lift=.065, support_landing=candidate_stops[0])
    if reference["status"] != "geometry_path_found":
        return dict(status="dock_opening_reference_unresolved", reference=reference, trials=[])
    base_rotation = Rotation.from_matrix(np.asarray(reference["waypoints"][-1]["payload_pose_slot"])[:3, :3])
    pp, frame = checker.pp, checker.scene.plan_from_slot
    full = checker.start.copy()
    mask = np.ones(len(full), dtype=bool)
    mask[checker.indices] = False
    checker.place(nominal, full, attach=True)
    pp.pinocchio_model.compute_forward_kinematics(full)
    initial_palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    payload_from_palm = np.linalg.solve(frame @ nominal, initial_palm)
    rows = []
    by_height = []
    for added in (0., .004, .008, .012, .018, .028, .043, .058):
        passes = []
        for landing, yaw in product(candidate_stops, (0., -15., 15.)):
            payload = np.eye(4)
            payload[:3, :3] = (Rotation.from_euler("z", yaw, degrees=True) * base_rotation).as_matrix()
            payload[:3, 3] = np.asarray(landing["xyz_slot_m"]) + [0., 0., added]
            row = dict(offset_from_original_m=landing["offset_from_original_m"], yaw_deg=yaw,
                       bottom_height_above_nominal_hover_m=added, payload_pose_slot=payload.tolist())
            rows.append(row)
            contacts = checker.scene.contacts(payload)
            if contacts:
                row.update(status="payload_contact_at_endpoint", contacts=contacts)
                continue
            checker.place(nominal, full, attach=True)
            goal = frame @ payload @ payload_from_palm
            quat = Rotation.from_matrix(goal[:3, :3]).as_quat()[[3, 0, 1, 2]]
            desired = mplib.Pose(p=goal[:3, 3], q=quat)
            diagnostic = StringIO()
            with redirect_stdout(diagnostic):
                status, q = pp.IK(desired, full.copy(), mask, n_init_qpos=24, return_closest=True, verbose=True)
            if status != "Success":
                row.update(status="closed_endpoint_rejected", reason=str(status),
                           collisions=sorted({s for s in diagnostic.getvalue().splitlines()
                                              if s.startswith("Collision between")}))
                continue
            q = np.asarray(q, dtype=float)
            pp.pinocchio_model.compute_forward_kinematics(q)
            actual_palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
            if desired.distance(actual_palm) > .003:
                row.update(status="closed_endpoint_pose_error")
                continue
            relative_motion = np.linalg.solve(frame, actual_palm.to_transformation_matrix()
                                              @ np.linalg.solve(initial_palm, frame))
            checks = []
            for label, initial_payload in hypotheses:
                checked = sweep_open_jaws(checker, relative_motion @ initial_payload, q)
                checks.append(dict(hypothesis=label, **checked))
                if checked["status"] != "opening_clear":
                    break
            row.update(status="opening_clear_across_poses" if len(checks) == len(hypotheses)
                       and all(c["status"] == "opening_clear" for c in checks) else "opening_not_verified",
                       jaw_checks=checks)
            if row["status"] == "opening_clear_across_poses":
                passes.append(row)
        by_height.append(dict(added_m=added, clear=len(passes)))
        if passes:
            return dict(status="static_dock_opening_found", trials=rows, by_height=by_height,
                        lowest_screened_added_m=added, motion_authorized=False)
    return dict(status="no_static_dock_opening_found", trials=rows, by_height=by_height, motion_authorized=False)


def screen_grip_height_opening(checker, model, nominal, hypotheses, landing_rows, lateral, home_depth, *,
                               center_scan=False):
    """Dry screen whether a different axial grip could open just over the dock."""
    from carry_check import FINGERS
    import mplib

    if not landing_rows:
        return dict(status="no_dock_footprint", trials=[], motion_authorized=False)
    pp, frame = checker.pp, checker.scene.plan_from_slot
    full = checker.start.copy()
    mask = np.ones(len(full), dtype=bool)
    mask[checker.indices] = False
    pp.pinocchio_model.compute_forward_kinematics(full)
    initial_palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    payload_from_palm = np.linalg.solve(frame @ nominal, initial_palm)
    reference = inspect_righting(checker.scene, model, nominal, lateral, home_depth, [0., 0., .006],
                                 turn_site_shift=(-.010, -.070, .012), aisle_first=True, egress_yaw=14.,
                                 return_lift=.065, support_landing=landing_rows[0])
    if reference["status"] != "geometry_path_found":
        return dict(status="dock_opening_reference_unresolved", reference=reference, trials=[], motion_authorized=False)
    orientation = np.asarray(reference["waypoints"][-1]["payload_pose_slot"])[:3, :3]
    report = []
    acm = checker.world.get_allowed_collision_matrix()
    shifts = ((.036, x) for x in (0., -.001, .001, -.0015, .0015, -.002, .002)) if center_scan else (
        (z, 0.) for z in (0., .012, .024, .036))
    for (change, center), landing, yaw, extra in product(shifts, landing_rows[:3],
                                                         (0., -18., 18.), (0., .004, .008)):
        payload = np.eye(4)
        payload[:3, :3] = (Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_matrix(orientation)).as_matrix()
        payload[:3, 3] = np.asarray(landing["xyz_slot_m"]) + [0., 0., extra]
        row = dict(grip_shift_up_axis_m=change, grip_shift_closing_axis_m=center, yaw_deg=yaw, dock_hover_extra_m=extra,
                   xy_offset_from_home_m=landing["offset_from_original_m"])
        report.append(row)
        contacts = checker.scene.contacts(payload)
        if contacts:
            row.update(status="payload_contact_at_endpoint", contacts=contacts)
            continue
        attachment = payload_from_palm.copy()
        attachment[2, 3] += change
        attachment[:3, 3] += center * attachment[:3, 1]
        goal = frame @ payload @ attachment
        q_wxyz = Rotation.from_matrix(goal[:3, :3]).as_quat()[[3, 0, 1, 2]]
        desired = mplib.Pose(p=goal[:3, 3], q=q_wxyz)
        checker.place(payload, full, attach=False)
        for finger in FINGERS:
            acm.set_entry(checker.label, finger, True)
        try:
            status, q = pp.IK(desired, full.copy(), mask, n_init_qpos=24, return_closest=True)
        finally:
            for finger in FINGERS:
                acm.set_entry(checker.label, finger, False)
        if status != "Success":
            row.update(status="closed_endpoint_rejected", reason=str(status))
            continue
        q = np.asarray(q, dtype=float)
        pp.pinocchio_model.compute_forward_kinematics(q)
        actual = pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
        if desired.distance(actual) > .003:
            row.update(status="closed_endpoint_pose_error")
            continue
        plan_error = actual.to_transformation_matrix() @ np.linalg.inv(goal)
        placement = np.linalg.solve(frame, plan_error @ frame @ payload)
        checks = []
        for label, initial in hypotheses:
            expected_pose = placement @ np.linalg.solve(nominal, initial)
            opening = sweep_open_jaws(checker, expected_pose, q)
            checks.append(dict(hypothesis=label, **opening))
        row.update(status="opening_clear_across_poses" if all(c["status"] == "opening_clear" for c in checks)
                   else "opening_not_verified", jaw_checks=checks)
    found = [r for r in report if r["status"] == "opening_clear_across_poses"]
    return dict(status="grip_height_opening_candidates_found" if found else "no_grip_height_opening_candidate",
                trials=report, candidates=found, motion_authorized=False)


def preview_upright_dock_return(checker, model, hypotheses, home_xy, previous_command):
    """Check a closed-grip return to a low hover and test jaw clearance there."""
    from held_cell_sweep import scene_primitives
    from recovery import Rejected

    if len(hypotheses) < 3:
        return dict(status="upright_return_needs_pose_bank", motion_authorized=False, trials=[])
    poses = [(name, np.asarray(p, dtype=float)) for name,p in hypotheses]
    if any(p.shape != (4, 4) or not np.isfinite(p).all() or p[2,2] < np.cos(np.deg2rad(6.)) for _,p in poses):
        raise ValueError("dock return starts with a confirmed upright package")
    scene = checker.scene
    rows = nearby_dock_landings(scene, model, scene_primitives(scene), home_xy, limit=4)
    if not rows:
        return dict(status="upright_return_no_supported_footprint", motion_authorized=False, trials=[])
    nominal = poses[0][1]
    axis = nominal[:3,0]
    heading = np.arctan2(axis[1], axis[0])
    trials = []
    for yaw, landing, extra in product((0.,18.,-18.,45.,-45.,90.,-90.,180.), rows, (0.,.004)):
        row = dict(yaw_deg=yaw, xyz_slot_m=landing["xyz_slot_m"], offset_from_original_m=landing["offset_from_original_m"],
                   hover_added_m=extra, status="return_payload_path_rejected")
        trials.append(row)
        end = np.eye(4)
        end[:3,:3] = Rotation.from_euler("z", heading+np.deg2rad(yaw)).as_matrix()
        end[:3,3] = np.asarray(landing["xyz_slot_m"])+[0.,0.,extra]
        raised = nominal.copy()
        raised[2,3] = max(nominal[2,3]+.045, end[2,3]+.065)
        aligned_yaw = raised.copy()
        aligned_yaw[:3,:3] = end[:3,:3]
        above = aligned_yaw.copy()
        above[:2,3] = end[:2,3]
        waypoints = [("upright_return_lift",raised), ("upright_return_reorient",aligned_yaw),
                     ("upright_transfer",above), ("upright_hover",end)]
        prev = nominal
        for phase, p in waypoints:
            prior = (prev[:3,3],Rotation.from_matrix(prev[:3,:3]))
            goal = (p[:3,3],Rotation.from_matrix(p[:3,:3]))
            bad = next((h for xyz, ang in pose_sweep(prior,goal) if (h:=scene.contacts(center_pose(xyz,ang,0.)))),None)
            if bad:
                row.update(failed_phase=phase, contacts=bad)
                break
            prev = p
        else:
            route = dict(status="geometry_path_found",waypoints=[dict(phase=phase,payload_pose_slot=p.tolist())
                                                               for phase,p in waypoints])
            try:
                arm = check_attached_righting(checker,nominal,model,route,checker.start,screen_terminal=True)
                row.update(status=arm["status"],arm={k:v for k,v in arm.items() if k!="arm_paths"})
                if arm["status"] != "arm_hover_preview_verified":
                    continue
                path, handoff = continuous_turn_commands(previous_command,checker.start[checker.indices],
                                                         np.concatenate(arm["arm_paths"]),float(checker.b.control_timestep))
                checked = audit_supported_turn_variants(checker, model, path, poses, None, None)
                row.update(status=checked["status"],joint_sweep=checked)
                if checked["status"] != "same_turn_checked_across_poses":
                    continue
                q0 = checker.start.copy()
                q1 = q0.copy()
                q1[checker.indices] = path[-1]
                motion = wrist_transform_in_slot(checker,q0,q1)
                jaws = [dict(hypothesis=name,**sweep_open_jaws(checker,motion@p,q1)) for name,p in poses]
                row.update(jaw_checks=jaws,status="upright_return_opening_blocked")
                if all(r["status"] == "opening_clear" for r in jaws):
                    row["status"] = "upright_return_and_opening_preview_verified"
                    return dict(**row,route=route,command_handoff=handoff,return_joint_path=path.tolist(),
                                trials=trials,motion_authorized=False,release_commanded=False)
            except Rejected as error:
                row.update(status="upright_return_arm_rejected",reason=str(error))
    return dict(status="no_verified_upright_dock_return", supported_landings=rows,trials=trials,motion_authorized=False)


def wrist_transform_in_slot(checker, before, after):
    pp = checker.pp
    pn = pp.pinocchio_model
    pn.compute_forward_kinematics(before)
    p0 = pn.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    pn.compute_forward_kinematics(after)
    p1 = pn.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    frame = checker.scene.plan_from_slot
    return np.linalg.solve(frame,p1@np.linalg.solve(p0,frame))


def lateral_neighbor_reliefs(scene, poses, label):
    """Screen translations that gain separation in every visual hypothesis."""
    clearance = mesh_clearance(scene, {label})
    starts = []
    for pose in poses:
        first = scene.contacts(pose)
        distance = clearance(pose)
        if not support_only(first) or not np.isfinite(distance) or distance < 0.:
            return dict(status="visual_lateral_start_rejected", choices=[])
        starts.append(({c["obstacle"]: c["depth_m"] for c in first}, distance))
    candidates = []
    failures = Counter()
    for dx, z in product((-.002, -.004, -.006, -.008, -.010, .002, .004), (0., .001, .003, .005)):
        move = np.array([dx, 0., z])
        gained = []
        rejected = False
        for pose, (pairs, baseline) in zip(poses, starts):
            active = dict(pairs)
            for t in np.linspace(0., 1., 17)[1:]:
                end = pose.copy()
                end[:3, 3] += t*move
                contacts = scene.contacts(end)
                if not contact_gate(contacts, active, t<.5):
                    failures["contact"] += 1
                    rejected = True
                    break
                active = {c["obstacle"]: min(active[c["obstacle"]], c["depth_m"]) for c in contacts}
                gap = float(clearance(end))
                if not np.isfinite(gap) or gap < baseline-1e-6:
                    failures["neighbor_clearance_decreased"] += 1
                    rejected = True
                    break
            if rejected:
                break
            gained.append(gap-baseline)
        if not rejected and min(gained) >= .0001:
            candidates.append(dict(offset_slot_m=move.tolist(), minimum_neighbor_gain_m=min(gained)))
        elif not rejected:
            failures["insufficient_gain"] += 1
    candidates.sort(key=lambda r: -r["minimum_neighbor_gain_m"])
    return dict(status="lateral_reliefs_found" if candidates else "no_lateral_relief", tested=28,
                choices=candidates, failures=dict(failures), starting_gaps_m=[d for _, d in starts])


def preview_lift_before_relief(checker, model, poses, previous_command, neighbor_id):
    """Require clearance from the right guide before the lateral motion."""
    from recovery import Rejected

    scene = checker.scene
    names = [n for n, _ in scene.obstacles]
    neighbor = [n for n in names if neighbor_id in n]
    guide = [n for n in names if "cola_guide_right_dock_" in n]
    if len(neighbor) != 1 or len(guide) != 1:
        return dict(status="lift_first_obstacles_unresolved", trials=[], motion_authorized=False)
    stock_gap = mesh_clearance(scene, set(neighbor))
    guide_gap = mesh_clearance(scene, set(guide))
    nominal = poses[0][1]
    trials = []
    for z, x in product((.006, .008, .010), (-.008, -.010, -.006)):
        up = np.array([0., 0., z])
        side = np.array([x, 0., 0.])
        row = dict(lift_m=z, lateral_m=x, status="lift_first_shape_rejected")
        trials.append(row)
        gains = []
        for tag, pose in poses:
            initial = scene.contacts(pose)
            if not support_only(initial):
                row.update(hypothesis=tag, reason="initial non-support contact", contacts=initial)
                break
            active = {c["obstacle"]: c["depth_m"] for c in initial}
            initial_stock = stock_gap(pose)
            minimum_guide = np.inf
            refused = False
            for stage, start, delta in (("prelift", np.zeros(3), up), ("lateral", up, side)):
                for t in np.linspace(0., 1., 17)[1:]:
                    end = pose.copy()
                    end[:3, 3] += start + t*delta
                    contacts = scene.contacts(end)
                    guide_distance, stock_distance = guide_gap(end), stock_gap(end)
                    if (initial_stock < 0. or not np.isfinite(stock_distance)
                            or stock_distance < initial_stock - 1e-6
                            or not contact_gate(contacts, active, stage == "prelift" and t < .5)
                            or (stage == "lateral" or t == 1.) and not guide_distance >= .0015):
                        row.update(hypothesis=tag, failed_stage=stage, fraction=float(t), contacts=contacts,
                                   guide_gap_m=guide_distance, stock_gap_m=stock_distance)
                        refused = True
                        break
                    active = {c["obstacle"]: min(active[c["obstacle"]], c["depth_m"]) for c in contacts}
                    if stage == "lateral" or t == 1.:
                        minimum_guide = min(minimum_guide, guide_distance)
                if refused:
                    break
            if refused or stock_distance-initial_stock < .0008:
                break
            gains.append(dict(hypothesis=tag, min_guide_gap_m=minimum_guide,
                              stock_gain_m=stock_distance-initial_stock))
        if len(gains) != len(poses):
            continue
        nodes = []
        for phase, shift in (("guide_prelift", up), ("lateral_neighbor_relief", up+side)):
            endpoint = nominal.copy()
            endpoint[:3, 3] += shift
            nodes.append(dict(phase=phase, payload_pose_slot=endpoint.tolist()))
        row["payload_gaps"] = gains
        route = dict(status="geometry_path_found", waypoints=nodes)
        try:
            arm = check_attached_righting(checker, nominal, model, route, checker.start)
            row.update(status=arm["status"], nominal_arm={k:v for k,v in arm.items() if k != "arm_paths"})
            if arm["status"] != "arm_hover_preview_verified":
                continue
            path, handoff = continuous_turn_commands(previous_command, checker.start[checker.indices],
                                                     np.concatenate(arm["arm_paths"]), float(checker.b.control_timestep))
            sweep = audit_supported_turn_variants(checker, model, path, poses, None, None)
            row.update(joint_sweep=sweep, handoff=handoff, status=sweep["status"])
            if sweep["status"] != "same_turn_checked_across_poses":
                continue
        except Rejected as error:
            row.update(status="lift_first_joint_path_rejected", reason=str(error))
            continue
        return dict(status="free_righting_bank_path_verified", trials=trials, joint_sweep=sweep,
                    handoff=handoff, payload_route=route, lateral_observation_only=True,
                    guide_label=guide[0], prelift_ticks=1+len(arm["arm_paths"][0]),
                    observation_joint_path=path.tolist(), observation_start_arm_rad=checker.start[checker.indices].tolist(),
                    observation_start_jaws_m=checker.start[checker.jaws].tolist(),
                    vision_hypotheses=[dict(name=tag, pose_slot=pose.tolist()) for tag,pose in poses],
                    motion_authorized=False)
    return dict(status="no_lift_first_relief", trials=trials, motion_authorized=False)


def preview_free_righting_bank(checker, model, bank, lateral, home_depth, previous_command, *,
                               guide_clearance_search=False, aisle_first=False, coupled_egress=False,
                               return_over_guide=False, screen_return_yaw=False, search_landing_band=False,
                               search_support_region=False, screen_rim_landing=False, measure_opening=False,
                               aisle_upright_only=False, forward_before_yaw=False, lateral_neighbor=None,
                               lateral_observation_only=False, lift_before_relief=False):
    from radial_pose import upright_to
    from recovery import Rejected

    estimates = bank.get("retained_hypotheses", [])
    if len(estimates) < 3:
        return dict(status="free_righting_needs_pose_bank", motion_authorized=False)

    def pose(center, axis):
        matrix = np.eye(4)
        matrix[:3, :3] = upright_to(axis)
        matrix[:3, 3] = center - .5 * model.z[-1] * axis
        return matrix

    centers = np.asarray([r["center_slot_m"] for r in estimates])
    axes = np.asarray([r["signed_axis_slot"] for r in estimates])
    mean = axes.mean(axis=0)
    nominal = pose(np.median(centers, axis=0), mean / np.linalg.norm(mean))
    has_fits = ["pose_slot" in r for r in estimates]
    if any(has_fits) and not all(has_fits):
        return dict(status="mixed_mesh_pose_evidence", motion_authorized=False)
    if all(has_fits):
        fitted = np.asarray([r["pose_slot"] for r in estimates], dtype=float)
        if (fitted.shape != (len(estimates),4,4) or not np.isfinite(fitted).all()
                or not np.allclose(fitted[:, 3], [0., 0., 0., 1.], atol=1e-6)
                or not np.allclose(fitted[:, :3, 2], axes, atol=1e-6)
                or not np.allclose(fitted[:, :3, 3]+.5*model.z[-1]*axes, centers, atol=1e-6)):
            return dict(status="verified_mesh_poses_inconsistent", motion_authorized=False)
        orientation = fitted[:, :3, :3]
        if not np.allclose(np.swapaxes(orientation, -1, -2)@orientation, np.eye(3), atol=1e-5) or (
                np.min(np.linalg.det(orientation)) < .9999):
            return dict(status="verified_mesh_rotations_invalid", motion_authorized=False)
        nominal[:3, :3] = Rotation.from_matrix(orientation).mean().as_matrix()
        nominal[:3, 3] = np.median(centers, axis=0)-.5*model.z[-1]*nominal[:3, 2]
        poses = [("nominal", nominal)] + [(r["name"], p) for r,p in zip(estimates,fitted)]
    else:
        poses = [("nominal", nominal)] + [(r["name"], pose(c, a)) for r, c, a in zip(estimates, centers, axes)]
    if lift_before_relief:
        if not aisle_upright_only or not lateral_observation_only or lateral_neighbor is None:
            raise ValueError("lift-first relief needs a qualified lateral observation")
        return preview_lift_before_relief(checker, model, poses, previous_command, lateral_neighbor)
    shifts = ((0., 0., .025), (0., -.030, .025), (0., -.060, .040)) if guide_clearance_search else ((0., 0., 0.),)
    if aisle_first:
        shifts = ((-.012, -.040, .005), (-.012, -.065, .015), (-.006, -.080, .025))
    candidates = [(shift, 0., 0., 0., None) for shift in shifts]
    if coupled_egress:
        sites = ((-.005, -.055, .006), (-.010, -.070, .012))
        if return_over_guide:
            routes = ((sites[1], 14.), (sites[0], 24.), (sites[1], 24.))
            if search_landing_band:
                rotations = (0., 7.5, -7.5, 15., -15., 22.5, -22.5, 30., -30., 45., -45., 60.)
                lateral_stops = tuple(dict.fromkeys((lateral[1], lateral[0], float(np.mean(lateral)))))
                candidates = [(sites[1], 14., .065, yaw, x) for yaw in rotations for x in lateral_stops]
            elif screen_return_yaw:
                rotations = (0., 15., -15., 30., -30., 45., -45., 60., -60., 90., -90.,
                             120., -120., 150., -150., 180.)
                candidates = [(sites[1], 14., .065, return_yaw, None) for return_yaw in rotations]
            else:
                candidates = [(site, yaw, lift, 0., None)
                              for lift in (.035, .065, .095) for site, yaw in routes]
        else:
            candidates = [(site, yaw, 0., 0., None)
                          for yaw in (14., 24., 34., -14., -24., -34.) for site in sites]
    supported_landings = []
    if search_support_region:
        from held_cell_sweep import scene_primitives

        if home_depth is not None:
            supported_landings = nearby_dock_landings(
                checker.scene, model, scene_primitives(checker.scene), [np.mean(lateral), home_depth])
        if not supported_landings:
            return dict(status="no_nearby_verified_support_footprint", motion_authorized=False, trials=[])
        if measure_opening:
            result = screen_dock_opening(checker, model, nominal, poses, supported_landings, lateral, home_depth)
            return dict(result, supported_landings=supported_landings)
        candidates = [(sites[1], 14., .065, yaw, row)
                      for row in supported_landings for yaw in (0., -15., 15., -30., 30.)]
    if screen_rim_landing:
        angles = [a for a in (10., 7., 4.) if rim_contact_band(model, a)[2] >= .003]
        candidates = [(sites[1], 14., .065, yaw, row, (tilt, heading))
                      for row in supported_landings[:8] for tilt in angles[:2]
                      for yaw, heading in ((0., 0.), (0., 90.), (0., 180.), (0., 270.),
                                           (15., 0.), (-15., 180.))]
        if not candidates:
            return dict(status="no_gravity_restoring_rim_landing", motion_authorized=False, trials=[],
                        supported_landings=supported_landings)
    else:
        candidates = [(*candidate, None) for candidate in candidates]
    if forward_before_yaw and not aisle_upright_only:
        raise ValueError("forward-first variants are scoped to held aisle observation")
    if aisle_upright_only:
        if not aisle_first or not coupled_egress or any((search_support_region, screen_rim_landing, measure_opening)):
            raise ValueError("aisle observation requires a separate aisle-first egress preview")
        candidates = [(site, yaw, 0., 0., None, None)
                      for site, yaw in product(((-.010, -.070, .012), (-.005, -.055, .006)),
                                               (14., 24., -14., -24.))]
    patterns = ((.56, .48, .55), (.56, .64, .40), (.38, .56, .52)) if forward_before_yaw else ((.56, .23, .70),)
    if forward_before_yaw:
        candidates = [c for c in candidates if c[1] == 24. and c[0] == (-.010, -.070, .012)]
    relief = None
    offsets = (None,)
    if lateral_observation_only and lateral_neighbor is None:
        raise ValueError("lateral observation requires the qualified neighboring object")
    if lateral_neighbor is not None:
        if not aisle_upright_only or forward_before_yaw:
            raise ValueError("lateral relief requires its own aisle observation preview")
        neighbors = [n for n, _ in checker.scene.obstacles if lateral_neighbor in n]
        if len(neighbors) != 1:
            return dict(status="lateral_neighbor_identity_unresolved", trials=[], motion_authorized=False)
        relief = lateral_neighbor_reliefs(checker.scene, [p for _, p in poses], neighbors[0])
        if not relief["choices"]:
            return dict(status=relief["status"], lateral_relief=relief, trials=[], motion_authorized=False)
        offsets = [c["offset_slot_m"] for c in relief["choices"][:3]]
        candidates = [c for c in candidates if c[1] == 24. and c[0] == (-.010, -.070, .012)]
    attempts = []
    for (shift, egress_yaw, return_lift, return_yaw, landing, rim_lean), shoulder, offset in product(candidates, patterns, offsets):
        support = landing if search_support_region else None
        landing_x = None if search_support_region else landing
        if lateral_observation_only:
            target = nominal.copy()
            target[:3, 3] += offset
            route = dict(status="geometry_path_found", waypoints=[
                dict(phase="lateral_neighbor_relief", payload_pose_slot=target.tolist())])
        else:
            route = inspect_righting(checker.scene, model, nominal, lateral, home_depth, [0., 0., .006],
                                     turn_site_shift=shift, aisle_first=aisle_first, egress_yaw=egress_yaw,
                                     return_lift=return_lift, return_yaw=return_yaw, landing_x=landing_x,
                                     support_landing=support, rim_lean=rim_lean, aisle_upright_only=aisle_upright_only,
                                     egress_shoulder=shoulder, lateral_relief=offset)
        trial = dict(status=route["status"], turn_site_shift_m=list(shift),
                     aisle_first=aisle_first, egress_yaw_deg=egress_yaw,
                     egress_shoulder_fractions=list(shoulder), lateral_relief_slot_m=offset,
                     upright_return_lift_m=return_lift, upright_return_yaw_deg=return_yaw,
                     candidate_landing_x_m=landing_x, physical_support=support,
                     rim_lean_deg=rim_lean, payload_route=route)
        attempts.append(trial)
        if route["status"] != "geometry_path_found":
            continue
        try:
            arm = check_attached_righting(checker, nominal, model, route, checker.start,
                                          screen_terminal=screen_return_yaw)
            trial.update(status=arm["status"], nominal_arm={k: v for k, v in arm.items() if k != "arm_paths"})
            if arm["status"] != "arm_hover_preview_verified":
                continue
            path, handoff = continuous_turn_commands(previous_command, checker.start[checker.indices],
                                                     np.concatenate(arm["arm_paths"]), float(checker.b.control_timestep))
            all_checks = audit_supported_turn_variants(checker, model, path, poses, None, None)
            trial.update(status="free_righting_bank_path_verified" if all_checks["status"] == "same_turn_checked_across_poses"
                         else "free_righting_bank_path_rejected", handoff=handoff, joint_sweep=all_checks)
            if trial["status"] == "free_righting_bank_path_verified":
                if aisle_upright_only:
                    trial.update(aisle_upright_only=not lateral_observation_only, observation_joint_path=path.tolist(),
                                 lateral_observation_only=lateral_observation_only,
                                 observation_start_arm_rad=checker.start[checker.indices].tolist(),
                                 observation_start_jaws_m=checker.start[checker.jaws].tolist(),
                                 vision_hypotheses=[dict(name=name, pose_slot=p.tolist()) for name, p in poses])
                break
        except Rejected as error:
            trial.update(status="free_righting_bank_path_rejected", reason=str(error))
    return dict(**attempts[-1], trials=attempts, supported_landings=supported_landings,
                lateral_relief=relief, motion_authorized=False)


def preview_guide_unload(checker, model, hypotheses, guide, anchor, normal, previous_command):
    """Try a short translation before attempting any more supported rotation."""
    from recovery import Rejected

    nominal = hypotheses[0][1]
    normal = np.asarray(normal, dtype=float)
    if normal.shape != (3,) or not np.isclose(np.linalg.norm(normal), 1., atol=.001) or normal[2] < .9:
        raise ValueError("guide unload requires a calibrated upper support normal")
    start_depth = next((c["depth_m"] for c in checker.scene.contacts(nominal) if c["obstacle"] == guide), None)
    if start_depth is None or start_depth <= 0.:
        return dict(status="nominal_guide_contact_unresolved", trials=[])
    inlane = np.array([-1., 0., 0.])
    inlane -= normal * float(inlane @ normal)
    measured = checker.start[checker.indices]
    trials = []
    for distance, inward in ((.0015, 0.), (.0015, .5), (.0025, 0.), (.0025, .5)):
        direction = normal + inward * inlane
        offset = distance * direction / np.linalg.norm(direction)
        end = nominal.copy()
        end[:3, 3] += offset
        terminal = checker.scene.contacts(end)
        depth = next((c["depth_m"] for c in terminal if c["obstacle"] == guide), 0.)
        trial = dict(offset_slot_m=offset.tolist(), starting_guide_overlap_m=start_depth,
                     terminal_guide_overlap_m=depth)
        trials.append(trial)
        if depth is None or depth > .5 * start_depth or any(c["obstacle"] != guide for c in terminal):
            trial.update(status="nominal_unload_not_supported", terminal_contacts=terminal)
            continue
        route = dict(status="geometry_path_found",
                     waypoints=[dict(phase="guide_unload", payload_pose_slot=end.tolist())])
        try:
            arm = check_attached_righting(checker, nominal, model, route, checker.start, pivot_support=guide)
            trial["nominal_arm"] = {k: v for k, v in arm.items() if k != "arm_paths"}
            if arm["status"] != "arm_hover_preview_verified":
                trial["status"] = "nominal_arm_rejected"
                continue
            commands, handoff = continuous_turn_commands(
                previous_command, measured, arm["arm_paths"][0], float(checker.b.control_timestep))
            swept = audit_supported_turn_variants(checker, model, commands, hypotheses, guide, anchor)
            trial.update(handoff=handoff, sweep=swept, status=swept["status"])
            if swept["status"] == "same_turn_checked_across_poses":
                return dict(status="guide_unload_verified", trials=trials, arm_path=commands.tolist())
        except Rejected as error:
            trial.update(status="guide_unload_rejected", reason=str(error))
    return dict(status="no_verified_guide_unload", trials=trials)


def contact_marker_height_sweep(checker, commands, anchor, lead_ticks):
    """Follow a point fixed to the grasp using commanded-palm forward kinematics."""
    pp = checker.pp
    model = pp.pinocchio_model
    full = checker.start.copy()
    plan = checker.scene.plan_from_slot
    marker = plan @ np.r_[anchor, 1.]
    model.compute_forward_kinematics(full)
    home = model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    palm_marker = np.linalg.solve(home, marker)
    previous = full[checker.indices].copy()
    heights = []
    samples = []
    for q in commands:
        for value in ((q + previous) * .5, q):
            full[checker.indices] = value
            model.compute_forward_kinematics(full)
            palm = model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
            height = float(np.linalg.solve(plan, palm @ palm_marker)[2] - anchor[2])
            samples.append(height)
        heights.append(samples[-1])
        previous = q
    return dict(minimum_height_delta_m=min(samples), lead_height_delta_m=heights[lead_ticks-1],
                final_height_delta_m=heights[-1], heights_at_commands_m=heights)


def preview_unloaded_turn(checker, model, hypotheses, geometry, previous_command):
    """Replan only 3 degrees from fresh observations after partial unload."""
    from recovery import Rejected

    measured = checker.start[checker.indices]
    trials = []
    for row in geometry.get("trials", []):
        sample = next((s for s in row.get("samples", []) if s["angle_deg"] == 3.), None)
        if sample is None:
            continue
        trial = dict(guide=row["guide"], anchor_slot_m=row["anchor_slot_m"])
        trials.append(trial)
        waypoints = []
        if row.get("lead_pose_slot") is not None:
            waypoints.append(dict(phase="guide_lead_lift", payload_pose_slot=row["lead_pose_slot"]))
        waypoints.append(dict(phase="supported_turn", payload_pose_slot=sample["pose_slot"]))
        route = dict(status="geometry_path_found", waypoints=waypoints)
        try:
            arm = check_attached_righting(checker, hypotheses[0][1], model, route, checker.start,
                                          pivot_support=row["guide"])
            trial["nominal_arm"] = {k: v for k, v in arm.items() if k != "arm_paths"}
            if arm["status"] != "arm_hover_preview_verified":
                trial["status"] = "nominal_arm_rejected"
                continue
            nominal = np.concatenate(arm["arm_paths"], axis=0)
            commands, handoff = continuous_turn_commands(
                previous_command, measured, nominal, float(checker.b.control_timestep))
            lead_ticks = len(arm["arm_paths"][0]) + 1 if len(waypoints) == 2 else 0
            if lead_ticks:
                anchor = np.asarray(row["anchor_slot_m"])
                marker = contact_marker_height_sweep(checker, commands, anchor, lead_ticks)
                trial["contact_marker_sweep"] = marker
                if marker["minimum_height_delta_m"] < -.00005 or marker["lead_height_delta_m"] < .0005:
                    trial["status"] = "prelift_marker_sweep_rejected"
                    continue
            swept = audit_supported_turn_variants(checker, model, commands, hypotheses, row["guide"],
                                                  row["anchor_slot_m"])
            trial.update(status=swept["status"], handoff=handoff, sweep=swept)
            if swept["status"] == "same_turn_checked_across_poses":
                return dict(status="unloaded_turn_verified", guide=row["guide"], trials=trials,
                            arm_path=commands.tolist(), lead_ticks=lead_ticks, anchor_slot_m=row["anchor_slot_m"])
        except Rejected as error:
            trial.update(status="unloaded_turn_rejected", reason=str(error))
    return dict(status="unloaded_turn_not_verified", trials=trials)


def initial_escapes(scene, start):
    initial = scene.contacts(start)
    if not support_only(initial):
        return dict(status="initial_geometry_rejected", contacts=initial, clear=[])
    samples = []
    for x, y in product((0., -.5, -.85), (0., -.5, -.85, .5)):
        move = np.array([x, y, 1.])
        move = .006 * move / np.linalg.norm(move)
        active = {c["obstacle"]: c["depth_m"] for c in initial}
        found = []
        for t in (.25, .5, .75, 1.):
            pose = start.copy()
            pose[:3, 3] += t * move
            contacts = scene.contacts(pose)
            if not contact_gate(contacts, active, True):
                found = contacts
                break
            active = {c["obstacle"]: min(active[c["obstacle"]], c["depth_m"]) for c in contacts}
        samples.append(dict(move_slot_m=move.tolist(), clear=not found and not active,
                            first_contacts=found, residual_support=sorted(active)))
    return dict(status="escape_directions_checked", contacts=initial,
                clear=[x["move_slot_m"] for x in samples if x["clear"]], samples=samples)


def check_route(scene, start, model, landing, righting, rise, angle, reverse, *, turn_translation=None,
                landing_approach_xy=None, aisle_first=False, egress_yaw=0., return_lift=0., return_yaw=0.,
                landing_bottom_z=.002, rim_lean=None, aisle_upright_only=False,
                egress_shoulder=(.56, .23, .70), lateral_relief=None):
    if aisle_upright_only and not aisle_first:
        raise ValueError("held upright observation requires an aisle-first route")
    egress_shoulder = np.asarray(egress_shoulder, dtype=float)
    if egress_shoulder.shape != (3,) or not np.all((0. < egress_shoulder) & (egress_shoulder < 1.)):
        raise ValueError("invalid coupled egress shoulder fractions")
    if not np.isfinite(egress_yaw) or abs(egress_yaw) > 35. or (egress_yaw and not aisle_first):
        raise ValueError("egress yaw requires a bounded aisle-first route")
    if not np.isfinite(return_lift) or not 0. <= return_lift <= .10 or (return_lift and not aisle_first):
        raise ValueError("upright return lift requires a bounded aisle-first route")
    if not np.isfinite(return_yaw) or abs(return_yaw) > 180. or (return_yaw and not return_lift):
        raise ValueError("upright return yaw requires a raised aisle-first route")
    height = float(model.z[-1])
    radius = float(model.radius.max())
    half = height / 2.
    r0 = Rotation.from_matrix(start[:3, :3])
    c0 = start[:3, 3] + r0.apply([0., 0., half])
    up = r0.apply([0., 0., 1.])
    cross = np.cross(up, [0., 0., 1.])
    theta = float(np.arccos(np.clip(up[2], -1., 1.)))
    if np.linalg.norm(cross) < 1e-6:
        cross = np.array([1., 0., 0.])
    turn = Rotation.from_rotvec(theta * cross / np.linalg.norm(cross))
    # Preserve the observed twist about the can or bottle axis while uprighting.
    upright = Rotation.from_euler("z", angle, degrees=True) * turn * r0
    initial = scene.contacts(start)
    if not support_only(initial):
        return dict(status="initial_geometry_rejected", contacts=initial, checked=0)
    active = {z["obstacle"]: z["depth_m"] for z in initial}
    reverse = np.asarray(reverse, dtype=float)
    # First leave the support and neighboring product in small measured steps.
    preparation = []
    entry = c0 + reverse
    if lateral_relief is not None:
        delta = np.asarray(lateral_relief, dtype=float)
        if (not aisle_upright_only or delta.shape != (3,) or not np.isfinite(delta).all()
                or abs(delta[0]) > .010 or abs(delta[1]) > 1e-9 or not 0. <= delta[2] <= .005):
            raise ValueError("lateral relief exceeds the aisle preview bounds")
        preparation.append(("lateral_neighbor_relief", c0+delta, r0))
        entry += delta
    early = entry + [-.005, 0., .020]
    # The lower bound for the rotating center is determined by full catalog
    # length and radius, not by the original upright bottom alone.
    rotate_z = max(float(c0[2] + rise), np.hypot(half, radius) + .004)
    raised = np.array([righting[0], righting[1], rotate_z])
    upright_center = raised.copy()
    turn_waypoints = [("righting_rotation", upright_center, upright)]
    if turn_translation is not None:
        translation = np.asarray(turn_translation, dtype=float)
        if (translation.shape != (3,) or not np.isfinite(translation).all()
                or abs(translation[0]) > .060 or not -.12 <= translation[1] < 0.
                or not 0. <= translation[2] <= .050):
            raise ValueError("out-of-range moving righting pivot")
        upright_center = raised + translation
        turn_vector = (upright * r0.inv()).as_rotvec()
        midway = raised + .56 * translation
        # Clear the lip before committing to the second half of the turn.
        halfway = Rotation.from_rotvec(.40 * turn_vector) * r0
        turn_waypoints = [("righting_rotation", midway, halfway), ("righting_rotation", upright_center, upright)]
    hover = np.array([landing[0], landing[1], upright_center[2] + return_lift])
    return_attitude = Rotation.from_euler("z", return_yaw, degrees=True) * upright if return_yaw else upright
    final = np.r_[landing, half + landing_bottom_z]
    landing_phase = "upright_hover"
    if rim_lean is not None:
        if not return_lift or landing_approach_xy is not None:
            raise ValueError("rim landing needs a raised, vertically aligned return route")
        rim_pose = rim_landing_hover(scene, model, np.r_[landing, landing_bottom_z], return_attitude, rim_lean)
        if rim_pose is None:
            return dict(status="rim_support_not_verified", failed_phase="rim_hover", checked=0)
        return_attitude = Rotation.from_matrix(rim_pose[:3, :3])
        final = rim_pose[:3, 3] + half * rim_pose[:3, 2]
        hover[:2] = final[:2]
        landing_phase = "rim_hover"
    return_nodes = []
    if return_lift:
        above_turn = np.r_[upright_center[:2], hover[2]]
        return_nodes.append(("upright_return_lift", above_turn, upright))
        if return_yaw or rim_lean is not None:
            return_nodes.append(("upright_return_reorient", above_turn, return_attitude))
    landing_nodes = []
    if landing_approach_xy is not None:
        shift = np.asarray(landing_approach_xy, dtype=float)
        if shift.shape != (2,) or not np.isfinite(shift).all() or np.linalg.norm(shift) > .018:
            raise ValueError("invalid approach offset above front landing")
        hover[:2] += shift
        # Ease to the calibrated stop while descending; all samples are still
        # checked with the actual target geometry upright.
        landing_nodes.append(("landing_alignment", final + np.r_[.30 * shift, .028], return_attitude))
    if aisle_first:
        if raised[1] >= early[1]:
            return dict(status="turn_site_not_toward_aisle", failed_phase="exit_to_aisle", checked=0)
        aisle = np.r_[raised[:2], early[2]]
        if egress_yaw:
            face_aisle = Rotation.from_euler("z", egress_yaw, degrees=True) * r0
            x, y, yaw = egress_shoulder
            shoulder = early + (aisle - early) * [x, y, 0.]
            shoulder_rot = Rotation.from_euler("z", yaw * egress_yaw, degrees=True) * r0
            approach = [("angle_into_aisle", shoulder, shoulder_rot), ("exit_to_aisle", aisle, face_aisle),
                        ("lift_for_turn", raised, face_aisle)]
        else:
            aligned = np.array([raised[0], early[1], early[2]])
            approach = [("near_lane_alignment", aligned, r0), ("exit_to_aisle", aisle, r0),
                        ("lift_for_turn", raised, r0)]
    else:
        approach = [("lift_for_turn", np.r_[early[:2], rotate_z], r0),
                    ("enter_turn_position", raised, r0)]
    waypoints = [
        *preparation,
        ("initial_reverse", entry, r0),
        ("near_lane_lift", early, r0),
        *approach,
        *turn_waypoints,
        *return_nodes,
        ("upright_transfer", hover, return_attitude),
        *landing_nodes,
        (landing_phase, final, return_attitude),
    ]
    if aisle_upright_only:
        waypoints = waypoints[:len(preparation)+2+len(approach)+len(turn_waypoints)]
    prior = (c0, r0)
    count = 0
    trace = []
    for ix, (phase, center, rot) in enumerate(waypoints):
        for position, attitude in pose_sweep(prior, (center, rot)):
            count += 1
            pose = center_pose(position, attitude, half)
            contacts = scene.contacts(pose)
            if not contact_gate(contacts, active, ix == 0):
                return dict(status="payload_collision", failed_phase=phase, contacts=contacts,
                            checked=count, failed_center_slot_m=position.tolist())
            active = {c["obstacle"]: min(active[c["obstacle"]], c["depth_m"]) for c in contacts}
        prior = (center, rot)
        trace.append(dict(phase=phase, payload_pose_slot=center_pose(center, rot, half).tolist()))
    return dict(status="geometry_path_found", checked=count, waypoints=trace,
                upright_bottom_slot_m=None if aisle_upright_only else [*landing, landing_bottom_z],
                turn_translation_m=None if turn_translation is None else translation.tolist(),
                scope="payload-only preview; robot, support, release, and re-grasp not verified")


def inspect_righting(scene, model, start, lateral, observed_home_y=None, reverse=None, *, final_yaw=0.,
                     turn_translation=None, landing_approach_xy=None, turn_site_shift=(0., 0., 0.),
                     aisle_first=False, egress_yaw=0., return_lift=0., return_yaw=0., landing_x=None,
                     support_landing=None, rim_lean=None, aisle_upright_only=False,
                     egress_shoulder=(.56, .23, .70), lateral_relief=None):
    if not -.01 <= lateral[0] <= lateral[1] <= .01:
        raise ValueError("invalid calibrated lateral stop band")
    y_center = .003 + float(model.radius.max())
    # Match the unchanged front-stop identity envelope. Do not move the stop
    # or change the downstream inventory index to make a landing pass.
    y_band = (y_center - .5 * model.radius.max(), y_center + .5 * model.radius.max())
    y = float(observed_home_y) if observed_home_y is not None else y_center
    landings = [(float(np.mean(lateral)), float(np.clip(y, *y_band))),
                (float(np.mean(lateral)), y_center + .004)]
    landing_bottom_z = .002
    if landing_x is not None:
        if not lateral[0] <= landing_x <= lateral[1]:
            raise ValueError("landing outside measured campaign lateral band")
        if observed_home_y is None or not y_band[0] <= y <= y_band[1]:
            return dict(status="original_landing_depth_unverified", front_detector_depth_band_m=y_band)
        landings = [(float(landing_x), y)]
    if support_landing is not None:
        point = np.asarray(support_landing["xyz_slot_m"], dtype=float)
        if (landing_x is not None or point.shape != (3,) or not np.isfinite(point).all()
                or abs(point[2]) > .012 or not support_landing["support"].startswith("feed_level_dock_")
                or np.linalg.norm(point[:2] - [np.mean(lateral), y]) > .0361):
            raise ValueError("invalid nearby physical support candidate")
        landings = [tuple(point[:2])]
        landing_bottom_z = point[2]
    center = start[:3, 3] + model.z[-1] / 2. * start[:3, 2]
    shift = np.asarray(turn_site_shift, dtype=float)
    if (shift.shape != (3,) or not np.isfinite(shift).all() or abs(shift[0]) > .020
            or not -.080 <= shift[1] <= 0. or not 0. <= shift[2] <= .050):
        raise ValueError("turn-site clearance offset is outside the verified planning range")
    turns = [(center[0] + shift[0] - dx, center[1] + shift[1] - dy)
             for dx, dy in ((.015, .006), (.025, .016), (.035, .028))]
    escapes = initial_escapes(scene, start)
    if escapes["status"] == "initial_geometry_rejected":
        return dict(escapes, front_detector_depth_band_m=y_band)
    directions = [reverse if reverse is not None else [.0001, -.0037, .0047]]
    # The first preference is the observed grasp's reverse direction. Other
    # candidates are tested only from the current hypothesis' own geometry.
    directions += escapes["clear"][:4]
    rejected = []
    rises = np.array([.047, .076, .105]) + shift[2]
    for motion, landing, turn, rise in product(directions, landings, turns, rises):
        result = check_route(scene, start, model, landing, turn, rise, final_yaw, motion,
                             turn_translation=turn_translation, landing_approach_xy=landing_approach_xy,
                             aisle_first=aisle_first, egress_yaw=egress_yaw,
                             return_lift=return_lift, return_yaw=return_yaw,
                             landing_bottom_z=landing_bottom_z, rim_lean=rim_lean, aisle_upright_only=aisle_upright_only,
                             egress_shoulder=egress_shoulder, lateral_relief=lateral_relief)
        if result["status"] == "geometry_path_found":
            return dict(result, rejected=rejected, front_detector_depth_band_m=y_band, escape_probe=escapes)
        if result["status"] == "initial_geometry_rejected":
            return dict(result, front_detector_depth_band_m=y_band)
        rejected.append(dict(result, landing_slot=landing, turn_slot=turn, center_rise_m=rise,
                             initial_move_slot_m=motion))
    return dict(status="no_spatial_path_in_tested_routes", rejected=rejected, front_detector_depth_band_m=y_band,
                escape_probe=escapes)


def check_arm_righting(checker, payload_start, model, route, preclosure, hypothesis, *, screen_terminal=False):
    """Check a previously qualified grasp attached to one visual payload hypothesis."""
    from recovery import Rejected

    if route["status"] != "geometry_path_found":
        return dict(status="arm_path_not_checked", detail=route["status"])
    approach = preclosure.get("approach") or {}
    predicted = approach.get("predicted_extraction") or {}
    if preclosure.get("status") != "shared_dry_run_validated" or predicted.get("status") != "extraction_path_validated":
        raise Rejected("no archived simultaneously qualified grip on both pose hypotheses")
    archived_pose = np.asarray(preclosure["hypotheses"][hypothesis]["slot_pose"])
    if not np.allclose(archived_pose, payload_start, rtol=0, atol=.001):
        raise Rejected("archived grasp and the current visual pose are different")
    full = np.asarray(approach["insertion"]["terminal_q"], dtype=float)
    if full.shape != checker.start.shape or not np.isfinite(full).all():
        raise Rejected("archived grasp terminal joints do not match the current robot")
    pad = next((x["bilateral_pad_evidence"] for x in predicted["pose_checks"]
                if x["hypothesis"] == hypothesis and x.get("bilateral_pad_evidence")), None)
    if pad is None:
        raise Rejected("archived grasp has no bilateral evidence for the righting hypothesis")
    full[checker.jaws] = pad["jaws_m"]
    return check_attached_righting(checker, payload_start, model, route, full, screen_terminal=screen_terminal)


def check_attached_righting(checker, payload_start, model, route, joints, *, screen_terminal=False,
                            leaving_neighbor=None, pivot_support=None):
    """Dry-check a closed grip from the given joint reading and visual object pose."""
    import mplib
    from carry_check import contact_depths, smooth_carry_timing, verify_sweep
    from recovery import Rejected

    if route["status"] != "geometry_path_found":
        return dict(status="arm_path_not_checked", detail=route["status"])
    full = np.asarray(joints, dtype=float).copy()
    if full.shape != checker.start.shape or not np.isfinite(full).all():
        raise Rejected("closed-grip joints do not match the current robot")
    pp, world, ix = checker.pp, checker.world, checker.indices
    checker.place(payload_start, full, attach=True)
    initial_geom = checker.scene.contacts(payload_start)
    allowed = {tuple(sorted((checker.label, contact["obstacle"]))): contact["depth_m"]
               for contact in initial_geom}
    initial = contact_depths(world)
    strict = {tuple(sorted((checker.label, leaving_neighbor)))} if leaving_neighbor else set()
    stationary_support = {tuple(sorted((checker.label, pivot_support)))} if pivot_support else set()
    if any(pair not in allowed or d > allowed[pair] + (1e-6 if pair in strict else .0001)
           for pair, d in initial.items()):
        return dict(status="arm_start_rejected", detail="additional contact at closed-jaw world",
                    contacts=[dict(pair=p, depth_m=d) for p, d in initial.items()])
    pp.pinocchio_model.compute_forward_kinematics(full)
    palm_initial = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    plan_from_slot = checker.scene.plan_from_slot
    object_from_palm = np.linalg.solve(plan_from_slot @ payload_start, palm_initial)
    half = model.z[-1] / 2.
    prior = (payload_start[:3, 3] + half * payload_start[:3, 2],
             Rotation.from_matrix(payload_start[:3, :3]))
    mask = np.ones(len(full), dtype=bool)
    mask[ix] = False
    if screen_terminal:
        from contextlib import redirect_stdout
        from io import StringIO

        terminal_payload = np.asarray(route["waypoints"][-1]["payload_pose_slot"])
        palm_goal = plan_from_slot @ terminal_payload @ object_from_palm
        quat = Rotation.from_matrix(palm_goal[:3, :3]).as_quat()[[3, 0, 1, 2]]
        desired = mplib.Pose(p=palm_goal[:3, 3], q=quat)
        out = StringIO()
        with redirect_stdout(out):
            result, _ = pp.IK(desired, full.copy(), mask, n_init_qpos=28, return_closest=True, verbose=True)
        if result != "Success":
            collisions = sorted({s for s in out.getvalue().splitlines() if s.startswith("Collision between")})
            return dict(status="terminal_pose_screen_rejected", failed_phase=route["waypoints"][-1]["phase"],
                        reason=str(result), sampled_collisions=collisions)
    report = []
    all_paths = []
    dt = float(checker.b.control_timestep)
    names = list(pp.robot.get_user_joint_names())
    for segment in route["waypoints"]:
        phase = segment["phase"]
        payload_pose = np.asarray(segment["payload_pose_slot"], dtype=float)
        end = (payload_pose[:3, 3] + half * payload_pose[:3, 2],
               Rotation.from_matrix(payload_pose[:3, :3]))
        start = full[ix].copy()
        joints = []
        refusing_pose = None
        contacts = initial if not report else {}
        constraints = world.get_allowed_collision_matrix()
        for pair in contacts:
            constraints.set_entry(*pair, True)

        def advance(last_center, last_rot, center, rot, subdivisions):
            nonlocal full, refusing_pose
            matrix = plan_from_slot @ center_pose(center, rot, half) @ object_from_palm
            quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
            goal = mplib.Pose(p=matrix[:3, 3], q=quat)
            status, next_q = pp.IK(goal, full.copy(), mask, n_init_qpos=12, return_closest=True)
            if status == "Success":
                delta = abs(next_q[ix] - full[ix])
                if np.max(delta) <= .23:
                    pp.pinocchio_model.compute_forward_kinematics(next_q)
                    link = pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
                    if goal.distance(link) > .003:
                        raise Rejected("righting IK exceeded pose tolerance")
                    full = np.asarray(next_q, dtype=float)
                    joints.append(full[ix].copy())
                    return
                joint = ix[int(np.argmax(delta))]
                refusal = (f"joint jump {names[joint]} from {full[joint]:.3f} to {next_q[joint]:.3f} rad "
                           f"({max(delta):.3f} rad)")
            else:
                refusal = str(status)
            if subdivisions <= 0 or phase not in ("righting_rotation", "upright_return_reorient",
                                                  "landing_alignment", "upright_hover", "rim_hover"):
                from contextlib import redirect_stdout
                from io import StringIO

                diagnostic = StringIO()
                with redirect_stdout(diagnostic):
                    pp.IK(goal, full.copy(), mask, n_init_qpos=4, return_closest=True, verbose=True)
                collisions = sorted({line for line in diagnostic.getvalue().splitlines()
                                     if line.startswith("Collision between")})
                refusing_pose = center_pose(center, rot, half).tolist()
                raise Rejected(f"IK stopped at {len(joints)} valid steps in {phase}: {refusal}; {collisions}")
            mid = (center + last_center) / 2.
            half_turn = Rotation.from_rotvec((rot * last_rot.inv()).as_rotvec() / 2.) * last_rot
            advance(last_center, last_rot, mid, half_turn, subdivisions - 1)
            advance(mid, half_turn, center, rot, subdivisions - 1)

        try:
            last_center, last_rot = prior
            for center, rot in pose_sweep(prior, end):
                advance(last_center, last_rot, center, rot, 2)
                last_center, last_rot = center, rot
        except Rejected as error:
            return dict(status="arm_righting_rejected", failed_phase=phase, reason=str(error), prior=report,
                        refused_pose_slot=refusing_pose)
        finally:
            for pair in contacts:
                constraints.set_entry(*pair, False)
        try:
            timed = smooth_carry_timing(joints, start, dt, 300)
            samples = verify_sweep(world, start, timed, contacts, strict_departures=strict,
                                   persistent_support=stationary_support)
        except Rejected as error:
            return dict(status="arm_righting_rejected", failed_phase=phase, reason=str(error), prior=report)
        if sum(len(x) for x in all_paths) + len(timed) > 900:
            return dict(status="arm_righting_rejected", failed_phase=phase, reason="total righting budget exceeded",
                        prior=report)
        report.append(dict(phase=phase, arm_steps=len(timed), swept_samples=samples))
        all_paths.append(timed.tolist())
        prior = end
    return dict(status="arm_hover_preview_verified", segments=report, arm_paths=all_paths,
                motion_authorized=False, note="nominal attached-payload path; uncertainty and release not verified")
