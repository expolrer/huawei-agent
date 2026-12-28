"""Run one bounded physical simulation probe at the checked can-body contact."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_body_station_replay29 import wrist_body_readback
from cherry_roll_wrench_audit29 import contact_points, impulse_wrench
from dataset_station import as_array, capture
from full_shelf_active_view import entity_names
from full_shelf_contact_release import scene_contacts
from full_shelf_recovery_probe import matrix
from recovery import Rejected


RIGHT = "r_gripper_finger_link"
PROBE_STEP_M = .008 / 107
MAX_AFTER_CONTACT_STEPS = 4
MAX_POINT_IMPULSE_NS = .014
MAX_STOCK_M = .0015
GAP_PROBE_EXTRA_STEPS = 8


def signed_upright_delta(axis_before, axis_after, visual_axis, up):
    sign = 1. if axis_before @ visual_axis > 0. else -1.
    before, after = (float(np.arcsin(np.clip(sign * (axis @ up), -1., 1.))) for axis in (axis_before, axis_after))
    return float(np.rad2deg(after - before))


def probe_stop_tick(first_touch, planned_last):
    return planned_last if first_touch is None else min(first_touch + MAX_AFTER_CONTACT_STEPS, planned_last)


def contact_cap(verification):
    samples = [x["contact_sample"] for x in verification["checked_hypotheses"]]
    if not samples or any(type(i) is not int or not 1 <= i < 100 for i in samples):
        raise Rejected("missing bounded first-contact samples in the verified geometry")
    # Never extrapolate past the latest observed in-model contact plus the short probe budget.
    return min(max(samples) + MAX_AFTER_CONTACT_STEPS, 54)


def read_gap_evidence(probe):
    if probe.get("status") != "probe_completed_without_contact" or probe.get("contact_commands") != 0:
        raise Rejected("gap extension requires the completed no-contact experiment")
    right = probe["peak_geometry_audit"]["sides"]["right"]
    actual = right["physical_both"]
    planned = right["planner"]
    gap = actual.get("gap_m", 0.)
    depth = max((x["depth_m"] for x in planned.get("contacts", [])), default=0.)
    if actual["status"] != "separated" or planned["status"] != "overlap" or not .0002 <= gap <= .0005:
        raise Rejected("observed physical gap is outside this diagnostic's reviewed bracket")
    if not .00055 <= depth <= .00085:
        raise Rejected("planning overlap is inconsistent with the expected geometry mismatch")
    return dict(physics_gap_m=gap, planning_overlap_m=depth, extra_ticks=GAP_PROBE_EXTRA_STEPS)


def screen_gap_extension(checker, family, route, allowed_depth):
    from mplib.collision_detection.fcl import CollisionRequest

    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    intended = {RIGHT, checker.label}
    peak = 0.
    for index, variant in enumerate(family):
        checker.place(variant, route[0])
        for q in route:
            checker.world.set_qpos_all(q[checker.indices])
            for collision in checker.world.check_collision(request):
                if {collision.link_name1, collision.link_name2} != intended:
                    raise Rejected(f"gap extension encounters another link or obstacle in hypothesis {index}")
                points = collision.res.get_contacts()
                depth = [float(p.penetration_depth) for p in points]
                if not depth or not np.isfinite(depth).all() or min(depth) < 0. or max(depth) > allowed_depth:
                    raise Rejected(f"target planning overlap exceeds the diagnostic uncertainty budget in hypothesis {index}")
                peak = max(peak, max(depth))
    return dict(hypotheses=len(family), contact_route_samples=len(route), peak_planning_overlap_m=peak)


class OneFingerProbe:
    def __init__(self, hold, shelf, target, frame, visual_axis, original_hook):
        self.hold, self.env, self.target = hold, hold.env, target
        self.hook = original_hook
        self.target_names = entity_names(target)
        self.deck = entity_names(shelf)
        self.robot = {name for link in hold.robot.get_links() for name in entity_names(link)}
        self.other = {name for actor in self.env.actors["products"].values() if actor is not target
                      for name in entity_names(actor)}
        self.origins = [(actor, matrix(actor)[:3, 3].copy()) for actor in self.env.actors["products"].values()
                        if actor is not target]
        self.anchors = scene_contacts(self.env)
        self.palm = next(link for link in hold.robot.get_links() if link.name == "gripper_link")
        self.start = matrix(target).copy()
        self.up = frame[:3, 2]
        self.visual_axis = frame[:3, :3] @ visual_axis
        self.roll_axis = np.cross(self.visual_axis, self.up)
        self.roll_axis /= np.linalg.norm(self.roll_axis)
        self.samples = []
        self.command = 0
        self.phase = "advance"
        self.after_retreat_frames = 0
        self.first_touch = None
        self.peak_neighbor_m = 0.

    def pose(self):
        t = matrix(self.target)
        return dict(
            delta_world_m=(t[:3, 3] - self.start[:3, 3]).tolist(),
            upright_change_deg=signed_upright_delta(self.start[:3, 2], t[:3, 2], self.visual_axis, self.up),
            rotation_deg=float(np.rad2deg(Rotation.from_matrix(t[:3, :3] @ self.start[:3, :3].T).magnitude())),
        )

    def inspect(self):
        self.hook()
        pairs = scene_contacts(self.env)
        touch, supported = False, False
        for pair, impulse in pairs.items():
            members = set(pair)
            if members & self.robot and members & (self.deck | self.target_names | self.other):
                if RIGHT not in members or not members & self.target_names:
                    raise Rejected(f"unexpected contact during single-finger probe: {pair}")
                if impulse > MAX_POINT_IMPULSE_NS:
                    raise Rejected("single-finger probe exceeded its impulse budget")
                touch = True
            if members & self.target_names and members & self.other:
                if pair not in self.anchors or impulse > self.anchors[pair] + .004:
                    raise Rejected("target contacted neighboring stock during the probe")
            if members & self.target_names and members & self.deck:
                supported = True
        if touch and self.phase == "advance" and self.first_touch is None:
            self.first_touch = self.command
        dt = float(self.env.scene.px.timestep)
        groups = contact_points(self, entity_names, dt)
        pivot = None
        vertical = moment = None
        if groups["deck"] and groups["right"]:
            positions, impulses = map(np.asarray, zip(*groups["deck"]))
            pivot = np.average(positions, axis=0, weights=np.linalg.norm(impulses, axis=1))
            force, torque = impulse_wrench(groups["right"], pivot, dt)
            vertical, moment = float(force @ self.up), float(torque @ self.roll_axis)
        evidence = dict(command=self.command, phase=self.phase, finger_contacts=len(groups["right"]),
                        deck_contacts=len(groups["deck"]), finger_vertical_n=vertical, righting_moment_nm=moment,
                        support_centroid_m=None if pivot is None else pivot.tolist(), **self.pose())
        self.samples.append(evidence)
        if np.linalg.norm(evidence["delta_world_m"]) > .003 or evidence["rotation_deg"] > 3.:
            raise Rejected("target left the verified short-probe envelope")
        if not supported:
            self.after_retreat_frames += 1
            if self.after_retreat_frames > 4:
                raise Rejected("target lost layer support")
        else:
            self.after_retreat_frames = 0

    def step(self, arm):
        self.command += 1
        self.hold.step(arm)
        self.peak_neighbor_m = max(self.peak_neighbor_m,
                                   max(float(np.linalg.norm(matrix(actor)[:3, 3] - initial))
                                       for actor, initial in self.origins))
        if self.peak_neighbor_m > MAX_STOCK_M:
            raise Rejected("neighbor moved more than 1.5 mm during probe")


def geometry_audit(checker, target, pose):
    """Read back planning and physics shapes without using either as a motion adjustment."""
    from sapien.physx import PhysxRigidDynamicComponent
    from cherry_contact_audit29 import compare_contact_geometry

    right = checker.b.agent.finger2_link._objs[0]
    rigid = target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
    if rigid is None:
        return dict(status="target_component_missing")
    saved = checker.start.copy()
    q = as_array(checker.b.agent.robot.get_qpos()).reshape(-1)[4:].astype(float)
    try:
        checker.place(pose, q)
        model = checker.pp.pinocchio_model
        model.compute_forward_kinematics(q)
        tip = model.get_link_pose(checker.pp.move_group_link_id).inv().to_transformation_matrix()
        return compare_contact_geometry(checker, tip, {"right": right, "target": rigid})
    finally:
        checker.place(pose, saved)


def run_probe(hold, shelf, target, frame, pose, model, aim, route, verification, original_hook, out, *, audit=None,
              extra_steps=0):
    before = out / "before_body_probe.npz"
    capture(hold.env.get_obs(), before, include_right_head=True)
    readback = wrist_body_readback(before, np.linalg.inv(frame), pose, np.asarray(aim), model)
    report = dict(status="probe_not_admitted", readback=readback, probe_commands=0, closure_commands=0)
    if readback["status"] != "visible_body_consistent":
        return report
    start = hold.joints_now()[4:11]
    if np.max(np.abs(start - route[0])) > .00035:
        report["reason"] = "precontact arm has not settled at the checked joint pose"
        return report
    end = min(contact_cap(verification) + extra_steps, len(route) - 1)
    guard = OneFingerProbe(hold, shelf, target, frame, pose[:3, 2], original_hook)
    observe_hook = hold.env._after_simulation_step
    if audit:
        report["precontact_geometry_audit"] = audit()
    hold.env._after_simulation_step = guard.inspect
    try:
        stop = 0
        for i in range(1, end + 1):
            guard.step(route[i])
            stop = i
            if i >= probe_stop_tick(guard.first_touch, end):
                break
        report["probe_advance_m"] = PROBE_STEP_M * stop
        report["peak_pose"] = guard.pose()
        capture(hold.env.get_obs(), out / "peak_body_probe.npz", include_right_head=True)
        if audit:
            report["peak_geometry_audit"] = audit()
        guard.phase = "retreat"
        for q in [*route[stop - 1::-1], *([route[0]] * 12)]:
            guard.step(q)
        if np.max(np.abs(hold.joints_now()[4:11] - route[0])) > .00035:
            raise Rejected("finger did not return to the verified precontact joint pose")
        report["status"] = "first_touch_probe_completed" if guard.first_touch else "probe_completed_without_contact"
        report["final_pose"] = guard.pose()
        capture(hold.env.get_obs(), out / "after_body_probe.npz", include_right_head=True)
    except (Rejected, RuntimeError) as exc:
        report.update(status="probe_guarded_stop", reason=str(exc), final_pose=guard.pose())
        raise
    finally:
        hold.env._after_simulation_step = observe_hook
        report.update(probe_commands=guard.command, first_touch=guard.first_touch,
                      contact_commands=len({s["command"] for s in guard.samples if s["finger_contacts"]}),
                      peak_neighbor_m=guard.peak_neighbor_m, offline_truth_only=True)
        (out / "body_probe_physical.json").write_text(json.dumps(dict(report, substeps=guard.samples),
                                                                indent=2, allow_nan=False) + "\n")
    return report
