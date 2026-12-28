"""Dry-run one joint route against both visually plausible package directions."""

from itertools import islice
import json

import numpy as np
from scipy.spatial.transform import Rotation

from active_view import unsigned_end_axis
from carry_check import FINGERS, contact_depths, plan_egress, verify_sweep
from dataset_station import as_array
from payload_geometry import PayloadScene, support_only
from pregrasp_check import load_planner, round_approaches, validate
from radial_pose import RadialProfile, upright_to
from recovery import Rejected


def refine_long_screen(sweep, jaws, radius):
    """Merge the original coupled sweep with the 10 um long-bottle diagnostic grid."""
    if (not .028 <= radius <= .034 or len(jaws) != 2 or len(set(jaws)) != 2
            or not np.isfinite(sweep).all()
            or not np.allclose(sweep[:, jaws], np.linspace(radius+.002, radius-.0025,
                               len(sweep))[:, None], atol=1e-9, rtol=0)
            or not np.array_equal(sweep[:, jaws[0]], sweep[:, jaws[1]])):
        raise Rejected("unexpected long-bottle aperture")
    widths = sweep[:, jaws[0]]
    extra = np.clip(radius + np.arange(200, -251, -1)/100000, widths[-1], widths[0])
    samples = np.unique(np.r_[widths, extra])[::-1]
    fine = np.repeat(sweep[:1].astype(float), len(samples), axis=0)
    fine[:, jaws] = samples[:, None]
    if not np.array_equal(fine[np.isin(samples, widths)], sweep):
        raise Rejected("long-bottle sweep changed original samples")
    return fine


def make_poses(middle, axis, height):
    poses = []
    for sign in (-1, 1):
        pose = np.eye(4)
        pose[:3, :3] = upright_to(sign * axis)
        pose[:3, 3] = middle - .5 * height * sign * axis
        poses.append(pose)
    return poses


def verify_held_route(env, target, frame, frozen_file, poses, plan):
    """Recheck the same route from measured arm and jaw joints after closure."""
    checker = SharedExitCheck(env, target, frame, frozen_file)
    lift, withdraw = (np.asarray(plan[key], dtype=float) for key in ("lift_path", "withdraw_path"))
    start = checker.start[checker.indices]
    start_error = float(np.max(np.abs(start - lift[0])))
    result = dict(status="post_close_route_rejected", start_joint_error_rad=start_error,
                  measured_jaws_m=checker.start[checker.jaws].tolist(), checked=[])
    if len(poses) != 2 or start_error > .006:
        result["reason"] = "grasp has moved away from the checked route start"
        return result
    for index, pose in enumerate(poses):
        pose = np.asarray(pose, dtype=float)
        contacts = checker.scene.contacts(pose)
        entry = dict(hypothesis=index, start_contacts=contacts)
        result["checked"].append(entry)
        if not support_only(contacts):
            entry["reason"] = "non-support contact at the RGB-D refitted pose"
            return result
        checker.place(pose, checker.start, attach=True)
        allowed = {tuple(sorted((checker.label, c["obstacle"]))): c["depth_m"] for c in contacts}
        try:
            initial = contact_depths(checker.world)
            if any(k not in allowed or depth > allowed[k] + .0001 for k, depth in initial.items()):
                raise Rejected("extra initial contact at measured jaw closure")
            entry["lift_samples"] = verify_sweep(checker.world, start, lift, initial)
            entry["withdraw_samples"] = verify_sweep(checker.world, lift[-1], withdraw, {})
        except Rejected as error:
            entry["reason"] = str(error)
            return result
    result["status"] = "post_close_two_pose_sweep_validated"
    return result


class SharedExitCheck:
    def __init__(self, env, target, frame, frozen_file):
        from dsynth.planning.utils import get_fcl_object_name

        self.b = env.unwrapped
        self.frame = frame
        self.planner = load_planner(env, frozen_file)
        self.pp = self.planner.planner
        self.world = self.pp.planning_world
        self.indices = self.pp.move_group_joint_indices
        self.label = get_fcl_object_name(target)
        self.scene = PayloadScene(self.world, self.planner, frame, self.label)
        self.start = as_array(self.b.agent.robot.get_qpos()).reshape(-1)[4:].astype(float)
        names = [joint.name for joint in self.b.agent.robot.get_active_joints()][4:]
        self.jaws = [names.index(f"{side}_gripper_finger_joint") for side in ("l", "r")]
        self.virtual_start = self.start.copy()

    def place(self, pose, q, attach=False):
        import mplib
        from mplib.collision_detection.fcl import FCLObject

        m = self.scene.plan_from_slot @ pose
        obj_pose = mplib.Pose(p=m[:3, 3], q=Rotation.from_matrix(m[:3, :3]).as_quat()[[3, 0, 1, 2]])
        if self.world.is_object_attached(self.label):
            self.world.detach_object(self.label, False)
        self.world.add_object(FCLObject(self.label, obj_pose, self.scene.shapes, self.scene.offsets))
        self.pp.robot.set_qpos(q, True)
        self.world.set_qpos_all(q[self.indices])
        if attach:
            self.world.attach_object(self.label, self.pp.robot.get_name(), self.pp.move_group_link_id, FINGERS)

    def closure(self, pose, terminal, closed, supported):
        self.place(pose, terminal, attach=True)
        limits = dict(supported)
        for i, q in enumerate(np.linspace(terminal, closed, 13)):
            self.pp.robot.set_qpos(q, True)
            self.world.set_qpos_all(q[self.indices])
            observed = contact_depths(self.world)
            for pair, depth in observed.items():
                if pair not in limits or depth > limits[pair] + .0001:
                    raise Rejected(f"virtual closure sample {i}: contact {pair} at {depth:.4f} m")
            limits = {pair: min(depth, limits[pair]) for pair, depth in observed.items()}
        return limits

    def approach(self, pose, pregrasp, insertion):
        self.place(pose, self.start)
        for q in np.linspace(self.start, self.virtual_start, 13):
            self.pp.robot.set_qpos(q, True)
            self.world.set_qpos_all(q[self.indices])
            if self.world.check_collision():
                raise Rejected("robot start or virtual pre-opening is in contact")
        route = np.vstack((pregrasp["arm_path"], insertion["arm_path"]))
        previous = np.vstack((self.start[self.indices], route[:-1]))
        for i, q in enumerate(np.stack(((previous + route) * .5, route), axis=1).reshape(-1, 7)):
            self.world.set_qpos_all(q)
            if self.world.check_collision():
                raise Rejected(f"robot approach sample {i}: conflicting contact")
        return 2 * len(route)

    def pad_contact(self, pose, terminal, radius, *, observe_contact=None, palm_support_max_m=None,
                    max_jaw_step_m=None, seek_finger=None, jaw_path_m=None, required_pads=None,
                    long_screen=False):
        from mplib.collision_detection.fcl import CollisionRequest

        self.place(pose, terminal)
        self.pp.pinocchio_model.compute_forward_kinematics(terminal)
        plan_from_palm = self.pp.pinocchio_model.get_link_pose(self.pp.move_group_link_id)
        palm_from_plan = plan_from_palm.inv().to_transformation_matrix()
        closed = terminal.copy()
        closed[self.jaws] = np.minimum(terminal[self.jaws], radius - .0025)
        if seek_finger is not None:
            if seek_finger not in FINGERS or jaw_path_m is not None:
                raise ValueError("single-pad search requires a named finger and no prescribed path")
            stationary = self.jaws[1 if seek_finger.startswith("l_") else 0]
            closed[stationary] = terminal[stationary]
        request = CollisionRequest(num_max_contacts=32, enable_contact=True)
        if palm_support_max_m is not None and not 0. < palm_support_max_m <= .00065:
            raise Rejected("palm support allowance must describe an existing shallow contact")
        count = 19
        if max_jaw_step_m is not None:
            if not .00010 <= max_jaw_step_m <= .00040:
                raise ValueError("fine jaw sweep step must be within 0.1 to 0.4 millimetres")
            count = max(count, 1 + int(np.ceil(np.max(abs(terminal[self.jaws] - closed[self.jaws])) / max_jaw_step_m)))
        if jaw_path_m is None:
            sweep = np.linspace(terminal, closed, count)
            if long_screen:
                if (max_jaw_step_m != .00015 or seek_finger is not None or required_pads is not None
                        or palm_support_max_m is not None):
                    raise ValueError("expected coupled dry pad check")
                sweep = refine_long_screen(sweep, self.jaws, radius)
        else:
            if long_screen:
                raise ValueError("cannot refine prescribed motion")
            path = np.asarray(jaw_path_m, dtype=float)
            if (path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all()
                    or not np.allclose(path[0], terminal[self.jaws], atol=1e-9, rtol=0.)
                    or np.any(path < closed[self.jaws] - 1e-9)
                    or np.any(np.diff(path, axis=0) > 1e-9)
                    or np.any(np.diff(path, axis=0) < -(max_jaw_step_m or .00015) - 1e-9)):
                raise ValueError("prescribed closure must replay bounded, monotonic jaw increments")
            sweep = np.repeat(terminal[None], len(path), axis=0)
            sweep[:, self.jaws] = path
        if required_pads is not None and (seek_finger is not None or not set(required_pads)
                                         or not set(required_pads) <= set(FINGERS)):
            raise ValueError("required pads must be valid fingers on the unchanged coupled path")
        goal = set(required_pads) if required_pads is not None else {seek_finger} if seek_finger else set(FINGERS)
        for sample, q in enumerate(sweep):
            self.pp.robot.set_qpos(q, True)
            self.world.set_qpos_all(q[self.indices])
            pads = {}
            palm_support = None
            for collision in self.world.check_collision(request):
                pair = {collision.link_name1, collision.link_name2}
                finger = (pair - {self.label}).pop() if len(pair) == 2 and self.label in pair else None
                contacts = collision.res.get_contacts()
                if observe_contact is not None:
                    for contact in contacts:
                        position = np.asarray(contact.pos)
                        palm = palm_from_plan[:3, :3] @ position + palm_from_plan[:3, 3]
                        depth = float(contact.penetration_depth)
                        observe_contact(dict(sample=sample, jaws_m=q[self.jaws].tolist(), pair=sorted(pair),
                                             fingertip=finger in FINGERS,
                                             palm_m=palm.tolist() if np.isfinite(palm).all() else None,
                                             depth_m=depth if np.isfinite(depth) else str(depth)))
                if finger == "gripper_link" and palm_support_max_m is not None:
                    depths = [float(c.penetration_depth) for c in contacts]
                    if not depths or not np.isfinite(depths).all() or min(depths) < 0. or max(depths) > palm_support_max_m:
                        raise Rejected("known target-palm support exceeded its measured shallow bound")
                    palm_support = max(depths)
                    continue
                if finger not in FINGERS:
                    raise Rejected(f"pad sweep contact outside target fingers: {sorted(pair)}")
                points = []
                for c in contacts:
                    depth = float(c.penetration_depth)
                    if not np.isfinite(depth) or not 0. <= depth <= .003:
                        raise Rejected("fingertip penetration or uncertain target contact during dry sweep")
                    palm = palm_from_plan[:3, :3] @ np.asarray(c.pos) + palm_from_plan[:3, 3]
                    # Fetch finger STL spans -29 to +31 mm in palm optical
                    # depth. Require the contacts to land away from its tips.
                    if np.isfinite(palm).all() and -.024 <= palm[2] <= .026:
                        points.append(float(palm[2]))
                if points:
                    pads.setdefault(finger, []).extend(points)
            if palm_support_max_m is not None and palm_support is None:
                raise Rejected("known palm support was lost in the virtual jaw sweep")
            if goal <= pads.keys() and (jaw_path_m is None or sample == len(sweep) - 1):
                return dict(jaws_m=q[self.jaws].tolist(), pad_depths_m=pads, palm_support_depth_m=palm_support,
                            sampled_jaw_positions=sample + 1,
                            **({"checked_widths_m": sweep[:sample + 1, self.jaws[0]].tolist()}
                               if long_screen else {}),
                            **({"jaw_path_m": sweep[:sample + 1, self.jaws].tolist()} if seek_finger else {}))
        raise Rejected("required inner-pad contact missing at the end of the virtual closure sweep")

    def check(self, poses, scene_contacts, pregrasp, insertion, model, lane_x, *, probe_pads=False,
              reverse_slot=None, avoid_gate=False, high_clearance=False, visibility=None,
              pitched_clearance=False, texture_palette=None):
        terminal = np.asarray(insertion["terminal_q"], dtype=float)
        closed = terminal.copy()
        closed[self.jaws] = np.minimum(terminal[self.jaws], model.radius.max() + .002)
        reports = []
        contacts_by_pose = []
        for i, (pose, contacts) in enumerate(zip(poses, scene_contacts)):
            try:
                n = self.approach(pose, pregrasp, insertion)
                pad = self.pad_contact(pose, terminal, float(model.radius.max())) if probe_pads else None
                allowed = {tuple(sorted((self.label, c["obstacle"]))): c["depth_m"] for c in contacts}
                contacts_by_pose.append(self.closure(pose, terminal, closed, allowed))
                reports.append(dict(hypothesis=i, arm_samples=n, closure_samples=13, bilateral_pad_evidence=pad))
            except Rejected as error:
                return dict(status="shared_approach_rejected", hypothesis=i, reason=str(error), verified=reports)
        if visibility is not None:
            common_windows = None
            for pose, evidence in zip(poses, reports):
                grip = closed.copy()
                grip[self.jaws] = evidence["bilateral_pad_evidence"]["jaws_m"]
                evidence["predicted_visibility"] = visibility.score(grip, pose)
                if texture_palette is not None:
                    windows = visibility.stable_texture_windows(grip, pose, texture_palette)
                    evidence["predicted_texture_windows"] = windows
                    passes = {tuple(x["head_pan_tilt_rad"]) for x in windows if x["passed"]}
                    common_windows = passes if common_windows is None else common_windows.intersection(passes)
            if texture_palette is not None and not common_windows:
                return dict(status="shared_texture_visibility_rejected", checks=reports)
            if any(x["predicted_visibility"]["status"] != "predicted_view_support" for x in reports):
                return dict(status="shared_visibility_rejected", checks=reports)
        for i, pose in enumerate(poses):
            self.place(pose, closed, attach=True)
            result = plan_egress(self.b, self.planner, self.frame, closed, model, pose, contacts_by_pose[i],
                                 {"hypothesis": i}, lane_x, shifts=(.030, .044, .055), reverse_slot=reverse_slot,
                                 avoid_gate=avoid_gate, high_clearance=high_clearance,
                                 pitched_clearance=pitched_clearance)
            if result["status"] != "extraction_path_validated":
                reports.append(dict(hypothesis=i, egress_rejections=result["rejected"]))
                continue
            other = 1 - i
            self.place(poses[other], closed, attach=True)
            lift, withdraw = (np.asarray(result[key], dtype=float) for key in ("lift_path", "withdraw_path"))
            try:
                count = verify_sweep(self.world, closed[self.indices], lift, contacts_by_pose[other])
                count += verify_sweep(self.world, lift[-1], withdraw, {})
            except Rejected as error:
                reports.append(dict(hypothesis=other, shared_egress_error=str(error)))
                continue
            return dict(result, verification="same approach, virtual jaw closure and egress for both signs",
                        dry_run_only=True, opposite_sign_sweep_samples=count, pose_checks=reports)
        return dict(status="shared_egress_rejected", checks=reports)


def overhead_routes(grasps, heights=(.062, .088)):
    for grasp in grasps:
        end = np.asarray(grasp["grasp_xyz"])
        for height in heights:
            above = end + [0., 0., height]
            start = above + [0., -.075, 0.]
            yield dict(grasp, xyz=start.tolist(), via_xyz=[above.tolist()], overflight_m=height,
                       route_mode="above_then_descend")


def axis_descent_routes(grasps, standoffs=(.070, .100)):
    for grasp in grasps:
        end = np.asarray(grasp["grasp_xyz"])
        forward = np.asarray(grasp["basis"])[:, 0]
        for standoff in standoffs:
            anchor = end - standoff * forward
            start = anchor + [0., -.055, 0.]
            yield dict(grasp, xyz=start.tolist(), via_xyz=[anchor.tolist()],
                       overflight_m=float(anchor[2] - end[2]), route_mode="above_then_axial_entry")


def align_temporal_can_pose(middle, axis, track):
    """Use the independently tracked visual center only when the two fits agree on identity."""
    if track is None or track.get("status") != "signed_axis_tracked":
        raise Rejected("temporal grasp centering requires a continuous calibrated visual track")
    refined_middle = np.asarray(track["final"]["center"], dtype=float)
    refined_axis = np.asarray(track["final"]["signed_axis"], dtype=float)
    if (refined_middle.shape != (3,) or refined_axis.shape != (3,)
            or not np.isfinite(refined_middle).all() or not np.isclose(np.linalg.norm(refined_axis), 1., atol=.001)):
        raise Rejected("malformed temporal can pose")
    dot = float(refined_axis @ axis)
    delta = refined_middle - middle
    if np.linalg.norm(delta) > .012 or abs(dot) < np.cos(np.deg2rad(6.)):
        raise Rejected("calibrated temporal pose disagrees with the independent visual fit")
    return refined_middle, axis, dict(center_correction_slot_m=delta.tolist(),
                                      correction_m=float(np.linalg.norm(delta)),
                                      axis_fit_disagreement_deg=float(np.rad2deg(np.arccos(np.clip(abs(dot), 0., 1.)))),
                                      orientation_kept=True, used_simulator_pose=False)


def jaw_centered_grasp(grasp, center_delta, *, fraction=1.):
    if not np.isfinite(fraction) or not 0. < fraction <= 1.:
        raise ValueError("jaw centering fraction must be above zero and at most one")
    jaw_axis = np.asarray(grasp["basis"], dtype=float)[:, 1]
    shift = jaw_axis * (fraction * float(jaw_axis @ center_delta))
    return dict(grasp, xyz=(np.asarray(grasp["xyz"]) + shift).tolist(),
                grasp_xyz=(np.asarray(grasp["grasp_xyz"]) + shift).tolist(),
                jaw_centering_shift_slot_m=shift.tolist())


def upper_can_grasp_specs(middle, axis, track, *, palm_inboard=False):
    """Use RGB-D to choose the upper half while keeping the original geometric fit."""
    align_temporal_can_pose(middle, axis, track)
    signed_axis = np.asarray(track["final"]["signed_axis"], dtype=float)
    sign = 1. if signed_axis @ axis > 0. else -1.
    attitudes = ((28., -58.), (28., -54.), (24., -48.), (32., -58.), (24., -67.), (30., -44.))
    levels = (.020, .014, .008, .003)
    if palm_inboard:
        # Larger positive lean along the signed axis puts the palm farther from the can's tip.
        attitudes = tuple((sign * lean, angle) for lean, angle in
                          ((42., -58.), (42., -72.), (48., -54.), (48., -68.), (54., -48.), (58., -66.)))
        levels = (.017, .011, .005)
    return [(lean, sign * upper, angle) for upper in levels
            for lean, angle in attitudes], sign


def release_oriented_grasps(origin, axis, model, height, points, sign):
    """Preflight extra approaches to the axial grip that cleared dock opening."""
    origin = np.asarray(origin, dtype=float)
    for lean, angle in ((28., -58.), (26., -58.), (30., -58.), (28., -54.), (28., -62.), (33., -58.)):
        for grasp in round_approaches(origin, axis, model.radius.max(), height, points,
                                     offsets=(.017*sign,), angles=(angle,), body_lean_deg=lean, jaw_sides=(-1.,)):
            jaw = np.asarray(grasp["basis"], dtype=float)[:, 1]
            for offset in (.0015, .002):
                centered = jaw_centered_grasp(grasp, jaw*offset)
                for route in axis_descent_routes((centered,), standoffs=(.070, .095)):
                    yield dict(route, release_axial_target_m=.017,
                               release_jaw_center_shift_m=offset, release_orientation_preview=True)


def preview_shared_exit(env, target, frame, asset, out, frozen_file, lane_x, *, narrow=False, overhead=False,
                        oblique=False, axial=False, reverse_entry=False, avoid_gate=False, high_clearance=False,
                        require_visibility=False, pitched_clearance=False, textured_visibility=False,
                        temporal_grasp_track=None, temporal_jaw_only=False, temporal_jaw_fraction=1.,
                        upper_grasp_track=None, upper_palm_inboard=False, release_oriented=False):
    model = RadialProfile.from_glb(asset)
    middle, axis, height = unsigned_end_axis(out, frame, asset)
    original_middle = middle.copy()
    correction = None
    if temporal_grasp_track is not None:
        middle, axis, correction = align_temporal_can_pose(middle, axis, temporal_grasp_track)
    if temporal_jaw_only and (correction is None or not require_visibility or not pitched_clearance):
        raise Rejected("jaw-only centering needs a calibrated pose and the guarded pitched route")
    upper_sign = None
    if release_oriented and upper_grasp_track is None:
        raise Rejected("release-oriented grasp requires the signed RGB-D can track")
    if upper_grasp_track is not None:
        if not require_visibility or not pitched_clearance:
            raise Rejected("upper grip needs the guarded pitched route and visual clearance")
        upper_specs, upper_sign = upper_can_grasp_specs(middle, axis, upper_grasp_track,
                                                       palm_inboard=upper_palm_inboard)
    poses = make_poses(middle, axis, height)
    checker = SharedExitCheck(env, target, frame, frozen_file)
    contacts = [checker.scene.contacts(p) for p in poses]
    receipts = [dict(hypothesis=i, slot_pose=p.tolist(), start_contacts=c, admissible=support_only(c))
                for i, (p, c) in enumerate(zip(poses, contacts))]
    if not all(r["admissible"] for r in receipts):
        return dict(status="shared_initial_geometry_rejected", hypotheses=receipts, arm_motion=False,
                    temporal_grasp_correction=correction)
    visibility = None
    if require_visibility:
        from grasp_visibility import GraspVisibility

        visibility = GraspVisibility(checker, asset)
        visibility.verify_calibration()
    with np.load(out / "visual_points.npz", allow_pickle=False) as data:
        points = data["after"]
    palette = None
    if textured_visibility:
        from close_refit import template_colors

        with np.load(out / "after.npz", allow_pickle=False) as rgbd:
            palette = template_colors(rgbd, points, np.linalg.inv(frame))
    kwargs = {}
    if narrow or overhead or oblique or axial:
        checker.virtual_start[checker.jaws] = np.minimum(checker.start[checker.jaws], model.radius.max() + .010)
        kwargs = dict(offsets=(-.021, -.014, .014, .021), angles=(-36., -48.), jaw_sides=(-1.,))
    if overhead or oblique:
        kwargs = dict(offsets=(-.021, -.014), angles=(-48., -67., -86.), jaw_sides=(-1.,))
    if oblique:
        kwargs = dict(offsets=(-.021, -.014), angles=(-48., -67.), jaw_sides=(-1.,))
    if require_visibility:
        specs = [(24., -.021, -48.), (27., -.021, -48.), (30., -.021, -48.),
                 (28., -.015, -48.), (28., -.021, -54.), (28., -.019, -58.)]
        if pitched_clearance:
            specs = specs[-2:] if textured_visibility else specs[-1:]
        if upper_sign is not None:
            specs = upper_specs
        offset_from_full = original_middle - middle if temporal_jaw_only else np.zeros(3)
        variations = (jaw_centered_grasp(grasp, middle - original_middle, fraction=temporal_jaw_fraction)
                      if temporal_jaw_only else grasp
                      for lean, offset, angle in specs
                      for grasp in round_approaches(poses[1][:3, 3] + offset_from_full, axis,
                                                     model.radius.max(), height, points,
                                                     body_lean_deg=lean, offsets=(offset,), angles=(angle,),
                                                     jaw_sides=(-1.,)))
        center_grasps = axis_descent_routes(variations, standoffs=(.070,))
        if release_oriented:
            center_grasps = release_oriented_grasps(poses[1][:3, 3], axis, model, height, points, upper_sign)
    else:
        if axial:
            kwargs = dict(offsets=(-.021,), angles=(-48.,), jaw_sides=(-1.,))
        leans = (24.,) if axial else ((18., 24.) if oblique else (0.,))
        center_grasps = (grasp for lean in leans
                         for grasp in round_approaches(poses[1][:3, 3], axis, model.radius.max(), height,
                                                        points, body_lean_deg=lean, **kwargs))
        if axial:
            center_grasps = axis_descent_routes(center_grasps)
        elif overhead or oblique:
            center_grasps = overhead_routes(center_grasps, heights=(.072,) if oblique else (.062, .088))
    with (out / "shared_route_attempts.jsonl").open("x", encoding="utf-8") as journal:
        def record(row):
            journal.write(json.dumps(row) + "\n")
            journal.flush()

        def admit(pre, ins, waypoint):
            reverse = -np.asarray(waypoint["basis"])[:, 0] if reverse_entry else None
            return checker.check(poses, contacts, pre, ins, model, lane_x, probe_pads=oblique or axial,
                                 reverse_slot=reverse, avoid_gate=avoid_gate, high_clearance=high_clearance,
                                 visibility=visibility, pitched_clearance=pitched_clearance, texture_palette=palette)

        approach = validate(env, frame, list(islice(center_grasps, 36)), frozen_file, admit_joint_route=admit,
                            dry_run_start_q=checker.virtual_start if narrow or overhead or oblique or axial else None,
                            record_attempt=record)
    if correction is not None and approach.get("chosen") is not None:
        jaw_axis = np.asarray(approach["chosen"]["basis"], dtype=float)[:, 1]
        correction["along_jaw_axis_m"] = float(jaw_axis @ correction["center_correction_slot_m"])
    if correction is not None:
        correction["centering_mode"] = "jaw_axis_only" if temporal_jaw_only else "full_center"
        correction["jaw_fraction"] = temporal_jaw_fraction if temporal_jaw_only else None
    upper_grasp = None
    if upper_sign is not None:
        chosen = approach.get("chosen")
        preferred = [.017] if release_oriented else sorted({upper_sign * offset for _, offset, _ in upper_specs},
                                                            reverse=True)
        upper_grasp = dict(axis_sign=upper_sign, palm_inboard=upper_palm_inboard,
                           preferred_axial_offsets_from_center_m=preferred,
                           chosen_axial_offset_from_center_m=None if chosen is None else
                           upper_sign * chosen["offset_m"])
    return dict(status=("shared_dry_run_validated" if (approach.get("predicted_extraction") or {}).get("dry_run_only")
                        else "shared_route_rejected"), hypotheses=receipts, approach=approach, arm_motion=False,
                release_oriented_preview=release_oriented,
                temporal_grasp_correction=correction,
                upper_grasp=upper_grasp,
                virtual_start_jaws_m=checker.virtual_start[checker.jaws].tolist(),
                narrowed_jaw_preview=narrow or overhead or oblique or axial, overhead_preview=overhead or oblique or axial,
                oblique_preview=oblique or axial, axial_preview=axial, reverse_entry_preview=reverse_entry,
                gate_bypass_preview=avoid_gate, high_clearance_preview=high_clearance,
                required_post_close_visibility=require_visibility, pitched_clearance_preview=pitched_clearance)
