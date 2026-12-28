"""Check a stationary, non-load-bearing right fingertip guide against the tilted bottle."""

import argparse
from functools import partial
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from full_shelf_recovery_probe import matrix
from carry_check import contact_depths
from full_shelf_supported_grasp import (approach_pace_ok, catalog_palm_anchor, fixed_payload_support_sweep,
                                        guarded_feedback_prefix, palm_hypotheses)
from full_shelf_supported_wrist import adaptive_support_nodes, paced_support_spline
from full_shelf_visual_probe import run
from payload_geometry import visual_matrix
from recovery import Rejected
from shelf_arm_frames import require_arm_frames
from shared_exit import SharedExitCheck
from wine_neck_handoff29 import SINGLE_PAD_STEP, STATIONS_SHA, common_jaw_path, probe


GUIDE = "r_gripper_finger_link"
DEPTH = .0004


def guide_alignment(point, normal, bottle, lateral):
    offset = np.asarray(point, dtype=float) - bottle[:3, 3]
    axis = bottle[:3, 2]
    inward = -(offset - offset @ axis * axis)
    n = np.asarray(normal, dtype=float)
    scale = np.linalg.norm(n) * np.linalg.norm(inward)
    if not np.isfinite(scale) or scale < 1e-8:
        raise Rejected("fingertip guide has no measurable radial contact normal")
    alignment = float(n @ inward / scale)
    # The collision library can return either normal sign depending on pair order.
    resistance = float(np.sign(alignment) * n @ lateral / np.linalg.norm(n))
    return abs(alignment), resistance, float(offset @ axis)


def check_guide_sample(checker, trial, q, palm_from_plan, lateral, request, guide, optical_min):
    pose, cap = trial
    package = checker.scene.plan_from_slot @ pose
    checker.pp.robot.set_qpos(q, True)
    checker.world.set_qpos_all(q[checker.indices])
    supported = False
    guides = []
    palm = {checker.label, "gripper_link"}
    tip = {checker.label, guide}
    for hit in checker.world.check_collision(request):
        pair = {hit.link_name1, hit.link_name2}
        contacts = hit.res.get_contacts()
        if not contacts:
            raise Rejected(f"contact without a finite witness: {sorted(pair)}")
        if pair == palm:
            depths = [float(c.penetration_depth) for c in contacts]
            if not all(0. < d <= cap for d in depths):
                raise Rejected("original shallow palm support exceeded its bound")
            supported = True
            continue
        if pair != tip:
            raise Rejected(f"stationary guide encounters a competing contact: {sorted(pair)}")
        for c in contacts:
            position = np.asarray(c.pos, dtype=float)
            optical = float(palm_from_plan[2, :3] @ position + palm_from_plan[2, 3])
            depth = float(c.penetration_depth)
            align, oppose, axial = guide_alignment(position, c.normal, package, lateral)
            if not 0. < depth <= DEPTH or not optical_min <= optical <= .031 or not .195 <= axial <= .235:
                raise Rejected(f"contact outside shallow shoulder guide band: depth={depth*1000:.3f}, "
                               f"optical={optical*1000:.3f}, axial={axial*1000:.3f} mm")
            if align < .55 or oppose < .25:
                raise Rejected(f"guide normal does not oppose lateral tipping: radial={align:.3f}, lateral={oppose:.3f}")
            guides.append(dict(virtual_depth_m=depth, optical_m=optical, axial_m=axial,
                               radial_alignment=align, lateral_component=oppose))
    if not supported:
        raise Rejected("the original palm must still support the bottle")
    return guides


def screen_stationary_guide(checker, fit, *, q=None, guide=GUIDE, optical_min=.026):
    from mplib.collision_detection.fcl import CollisionRequest

    pose = visual_matrix(fit)
    _, variants = palm_hypotheses(checker, pose)
    q = checker.start.copy() if q is None else q.copy()
    lateral = checker.scene.plan_from_slot[:3, 0]
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(q)
    palm_from_plan = fk.get_link_pose(checker.pp.move_group_link_id).inv().to_transformation_matrix()
    start = q[checker.jaws]
    if min(start) <= .020:
        raise Rejected("physical opening is already at the lower command limit")
    path = common_jaw_path(start, .020, SINGLE_PAD_STEP)
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    witnesses = []
    first_hits = []
    rejection = []
    for index, trial in enumerate(variants):
        checker.place(trial[0], checker.start)
        found = {}
        for i, jaws in enumerate(path):
            sample = q.copy()
            sample[checker.jaws] = jaws
            try:
                points = check_guide_sample(checker, trial, sample, palm_from_plan, lateral, request, guide, optical_min)
            except Rejected as error:
                rejection.append(dict(hypothesis=index, sample=i, jaws_m=jaws.tolist(), reason=str(error)))
                break
            if points:
                found[i] = points
        first_hits.append(next(iter(found), None))
        witnesses.append(found)
    common = set.intersection(*(set(w) for w in witnesses))
    result = dict(status="no_shared_fingertip_guide", geometry_only=True, holding_or_lifting=False, guide=guide,
                  first_guide_samples=first_hits, safety_stops=rejection, closure_commands=0)
    if not common:
        return result
    finish = min(common)
    return dict(result, status="shared_stationary_fingertip_guide_geometry_verified",
                jaw_path_m=path[:finish + 1].tolist(), common_terminal_sample=finish,
                terminal_witnesses=[w[finish] for w in witnesses])


def virtual_first_touch(checker, pose, seed, side):
    pair = tuple(sorted((checker.label, f"{side}_gripper_finger_link")))
    axis = checker.jaws[0 if side == "l" else 1]
    checker.place(pose, seed)
    for opening in np.linspace(seed[axis], .020, 178):
        q = seed.copy()
        q[axis] = opening
        checker.pp.robot.set_qpos(q, True)
        checker.world.set_qpos_all(q[checker.indices])
        contacts = contact_depths(checker.world)
        if pair in contacts:
            return float(opening)
    return None


def guide_center_targets(right_touch, left_touch, *, limit=.005):
    if not np.isfinite([right_touch, left_touch]).all() or not .005 <= limit <= .011:
        raise Rejected("left-right opening correction requires both virtual contact witnesses")
    differential = max(0., .5 * (right_touch - left_touch))
    return sorted({min(limit, differential + reserve) for reserve in (.0005, .0015, .0025)})


def contour_offset(distance, radial, tangent):
    radius = float(np.linalg.norm(radial))
    if not np.isfinite(radius) or not .008 <= radius <= .040 or not 0. <= distance <= .88 * radius:
        raise Rejected("left-guide travel exceeds the visually measured contact contour")
    return tangent * distance + radial * (np.sqrt(1. - (distance / radius)**2) - 1.)


def contour_wrist_pose(palm, anchor, radial, tangent, distance, turn_fraction):
    """Move the measured material contact point, not the wrist frame origin."""
    if not 0. <= turn_fraction <= 1.:
        raise Rejected("invalid fraction of bottle contour wrist turn")
    displacement = contour_offset(distance, radial, tangent)
    axis = np.cross(radial / np.linalg.norm(radial), tangent)
    angle = np.arcsin(distance / np.linalg.norm(radial)) * turn_fraction
    turn = Rotation.from_rotvec(axis * angle).as_matrix()
    goal = palm.copy()
    goal[:3, :3] = turn @ palm[:3, :3]
    goal[:3, 3] = anchor + displacement + turn @ (palm[:3, 3] - anchor)
    return goal


def blend_guide_pose(straight, curved, fraction):
    t = np.clip((fraction - .50) / .30, 0., 1.)
    weight = 1. - t**3 * (10. - 15. * t + 6. * t**2)
    result = straight.copy()
    result[:3, 3] += weight * (curved[:3, 3] - straight[:3, 3])
    delta = Rotation.from_matrix(curved[:3, :3] @ straight[:3, :3].T).as_rotvec()
    result[:3, :3] = Rotation.from_rotvec(weight * delta).as_matrix() @ straight[:3, :3]
    return result


def pitch_guide_transition(pose, material_point, tangent, fraction, pitch_deg):
    if abs(pitch_deg) > 3. or not np.isfinite(pitch_deg):
        raise Rejected("guide transition tilt exceeds the local checked window")
    if not .42 < fraction < .90 or pitch_deg == 0.:
        return pose.copy()
    u = np.clip((fraction - .42) / .48, 0., 1.)
    turn = Rotation.from_rotvec(tangent * np.deg2rad(pitch_deg) * np.sin(np.pi * u)**2).as_matrix()
    result = pose.copy()
    result[:3, :3] = turn @ pose[:3, :3]
    result[:3, 3] += (pose[:3, :3] - result[:3, :3]) @ material_point
    return result


def opposite_guide_routes(checker, fit, dt, *, limit=.005, allow_observation=False, follow_contour=False,
                          roll_contour=False, blend_contour=False, transition_pitch=False):
    pose = visual_matrix(fit)
    pair, variants = palm_hypotheses(checker, pose)
    seed = checker.start.copy()
    touches = {side: virtual_first_touch(checker, pose, seed, side) for side in ("l", "r")}
    result = dict(status="opposite_guide_not_admitted", closure_commands=0, arm_commands=0,
                  geometry_only=True, virtual_single_finger_touch_m=touches, candidates=[], follow_contour=follow_contour,
                  roll_contour=roll_contour, blend_contour=blend_contour, transition_pitch=transition_pitch)
    if any(w is None for w in touches.values()):
        return dict(result, reason="missing one side of the virtual guiding contact")
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(seed)
    palm = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    jaw_axis = palm[:3, 1]
    anchor = catalog_palm_anchor(checker, pose, pair)
    package = checker.scene.plan_from_slot @ pose
    offset = anchor - package[:3, 3]
    normal = offset - (offset @ package[:3, 2]) * package[:3, 2]
    if np.linalg.norm(normal) < .008:
        return dict(result, reason="palm contact does not define a radial relief direction")
    outward = normal / np.linalg.norm(normal)
    tangent = jaw_axis - (jaw_axis @ package[:3, 2]) * package[:3, 2] - (jaw_axis @ outward) * outward
    if np.linalg.norm(tangent) < .6:
        return dict(result, reason="jaw axis does not give a reliable tangent to the bottle contact")
    tangent /= np.linalg.norm(tangent)
    mask = np.ones(len(seed), dtype=bool)
    mask[checker.indices] = False
    targets = guide_center_targets(touches["r"], touches["l"], limit=limit)
    candidates = [(targets[len(targets)//2], pitch) for pitch in (-2.5, 2.5)] if transition_pitch else [
        (advance, 0.) for advance in targets]
    material_point = palm[:3, :3].T @ (anchor - palm[:3, 3])
    for advance, pitch in candidates:
        row = dict(jaw_axis_translation_m=advance, transition_pitch_deg=pitch)
        result["candidates"].append(row)

        def goal(u):
            if blend_contour:
                straight = palm.copy()
                straight[:3, 3] += u * advance * jaw_axis
                if u >= .8:
                    blend = straight
                else:
                    curved = contour_wrist_pose(palm, anchor, normal, tangent, u * advance, .5)
                    blend = blend_guide_pose(straight, curved, u)
                return pitch_guide_transition(blend, material_point, tangent, u, pitch) if pitch else blend
            if roll_contour:
                return contour_wrist_pose(palm, anchor, normal, tangent, u * advance, .5)
            target = palm.copy()
            target[:3, 3] += (contour_offset(u * advance, normal, tangent) if follow_contour else
                              u * advance * jaw_axis)
            return target

        try:
            nodes, row["keyframes"] = adaptive_support_nodes(
                checker, pose, seed, mask, goal, outward, pair, fractions=(.25, .5, .75, 1.),
                max_outward_m=.004 if follow_contour else .002, max_branch_bisections=2, refine_contact_depths=True,
                support_headroom_m=.000035)
            if not nodes or row["keyframes"][-1].get("fraction") != 1. or "inset_m" not in row["keyframes"][-1]:
                raise Rejected("left-guide translation loses the prior shallow palm contact")
            start = seed[checker.indices]
            q = seed.copy()
            q[checker.indices] = nodes[-1]
            row["virtual_terminal_touch_m"] = {side: virtual_first_touch(checker, pose, q, side)
                                               for side in ("l", "r")}
            row["closure"] = screen_stationary_guide(checker, fit, q=q, guide="l_gripper_finger_link", optical_min=.018)
            full_contact = row["closure"]["status"] == "shared_stationary_fingertip_guide_geometry_verified"
            all_plausible = all(i is not None for i in row["closure"]["first_guide_samples"])
            if not (full_contact or allow_observation and all_plausible):
                continue
            path = paced_support_spline(start, nodes, dt, local_timing=True)
            if not 1 <= len(path) <= 120 or not approach_pace_ok(np.repeat(start[None], 2, axis=0),
                                                                 np.vstack((path, path[-1:])), dt):
                raise Rejected("left-guide path exceeds the original pace budget")
            require_arm_frames(checker, start, path, row)
            row["support_sweep"] = fixed_payload_support_sweep(checker, pair, variants, path)
            return dict(result, status="opposite_guide_route_checked" if full_contact else
                        "opposite_guide_observation_route_checked", arm_path_rad=path.tolist())
        except Rejected as exc:
            row["reason"] = str(exc)
    return result


def screen(hold, shelf, target, before, nominal, search, model, out, *, planner, fit, opposite=False,
           measured_differential=False, observe_guide=False, follow_contour=False, roll_contour=False,
           blend_contour=False, transition_pitch=False):
    checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
    try:
        if opposite:
            checker.shelf_arm_frames = hold.shelf_arm_frames
            plan = opposite_guide_routes(checker, fit, float(hold.env.control_timestep),
                                         limit=.011 if measured_differential else .005,
                                         allow_observation=observe_guide, follow_contour=follow_contour,
                                         roll_contour=roll_contour, blend_contour=blend_contour,
                                         transition_pitch=transition_pitch)
            if not measured_differential or plan["status"] not in ("opposite_guide_route_checked",
                                                                  "opposite_guide_observation_route_checked"):
                return plan
            path = np.asarray(plan["arm_path_rad"])
            live = guarded_feedback_prefix(
                hold, shelf, target, before, nominal, search, model, out, planner=planner, fit=fit,
                path=path, command_budget=len(path), allow_outward_replan=True, full_adaptive_route=True,
                contact_lookahead=True, max_observation_span=3, max_visual_shift_m=.001)
            count = sum(m.get("motion", {}).get("arm_commands", 0) for m in live["moves"])
            result = dict(plan, live_shift=live, arm_commands=count, geometry_only=(count == 0),
                          status="opposite_guide_shift_stopped")
            if live["status"] != "staged_feedback_prefix_verified":
                return result
            readback = SharedExitCheck(hold.env, target, matrix(shelf), planner)
            new_fit = live["moves"][-1]["visual_fit"]["catalog_pose"]
            try:
                guide = screen_stationary_guide(readback, new_fit, guide="l_gripper_finger_link", optical_min=.018)
            except Rejected as exc:
                return dict(result, status="opposite_guide_live_not_admitted", reason=str(exc))
            admitted = guide["status"] == "shared_stationary_fingertip_guide_geometry_verified"
            return dict(result, status="opposite_guide_live_endpoint_checked" if admitted else
                        "opposite_guide_live_not_admitted", live_closure=guide)
        return screen_stationary_guide(checker, fit)
    except Rejected as error:
        return dict(status="no_shared_fingertip_guide", geometry_only=True, reason=str(error), closure_commands=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--opposite", action="store_true")
    p.add_argument("--measured-differential", action="store_true")
    p.add_argument("--observe-guide", action="store_true")
    p.add_argument("--follow-contour", action="store_true")
    p.add_argument("--roll-contour", action="store_true")
    p.add_argument("--blend-contour", action="store_true")
    p.add_argument("--transition-pitch", action="store_true")
    a = p.parse_args()
    if a.measured_differential and not a.opposite:
        p.error("measured opening differential is only used for the opposite side guide")
    if a.observe_guide and not a.measured_differential:
        p.error("guide observation requires the measured opposite-side correction")
    if a.follow_contour and not a.observe_guide:
        p.error("contact contour following is only enabled for the open-jaw observation route")
    if a.roll_contour and not a.follow_contour:
        p.error("the wrist turn must follow the measured contact contour")
    if a.blend_contour and not a.roll_contour:
        p.error("the straight endpoint is blended from the guarded roll contour")
    if a.transition_pitch and not a.blend_contour:
        p.error("transition pitch is limited to the blended guard route")
    root = a.root.resolve(strict=True)
    stations = a.aligned_stations.resolve(strict=True)
    if hashlib.sha256(stations.read_bytes()).hexdigest() != STATIONS_SHA:
        p.error("requires the verified 29 station alignment")
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(probe, planner=a.planner.resolve(strict=True),
                     support_probe=partial(screen, opposite=a.opposite, measured_differential=a.measured_differential,
                                           observe_guide=a.observe_guide, follow_contour=a.follow_contour,
                                           roll_contour=a.roll_contour, blend_contour=a.blend_contour,
                                           transition_pitch=a.transition_pitch),
                     shelf_cell_root=shelf if a.opposite else None),
        published_shelf=shelf,
        aligned_stations=(stations, STATIONS_SHA))
