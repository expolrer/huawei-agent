"""Observation-only probe for an already initialized RoboBenchMart sim scene.

The caller must prepare the original fixed-station collision world and the
three untouched stock bodies. Nothing here retires a body or closes a grasp.
"""
import numpy as np

from depth_grasp_frontlock import rays
from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_frontlock_mask import visible_mask
from depth_grasp_guarded_frontlock import GuardedFrontLock
from depth_grasp_recovery_handoff import (
    MAX_SETTLE_TICKS, MAX_TARGET_SHIFT_M, SETTLE_SPEED_RAD_S,
    TRACKING_TOLERANCE_RAD, collision_probes,
)
from depth_grasp_retime import envelope
from depth_grasp_visual_pregrasp import measured_pixels_in_slot, pregrasp_candidate


class ObservationRejected(ValueError):
    pass


CAMERAS = ("head", "wrist")


class ObservationVision:
    """Camera-only observation of a freshly verified, intact first-row lane."""
    def __init__(self, spec, slot):
        self.spec, self.slot = spec, slot
        self.envelope = SlotEnvelope(spec["diameter_m"], spec["first_row_setback_m"])
        self.lock = GuardedFrontLock(self.envelope, spec["height_m"], 0)

    def observe(self, depths, intrinsics, poses):
        if not len(depths) == len(intrinsics) == len(poses) == 2:
            raise ValueError("Need synchronized head and wrist depth")
        directions = [rays(d.shape, k) for d, k in zip(depths, intrinsics)]
        status, fit, pixels = self.lock.observe(depths, directions, poses, self.slot)
        points = []
        for d, k, t, idx in zip(depths, directions, poses, pixels):
            mask = visible_mask(d, k, t, self.slot, fit, idx,
                                self.spec["diameter_m"], self.spec["height_m"])
            points.append(measured_pixels_in_slot(d, k, np.flatnonzero(mask), t, self.slot))
        if len(points) != 2:
            points = [np.empty((0, 3)), np.empty((0, 3))]
        candidate = pregrasp_candidate(self.envelope, self.spec["height_m"], fit, points, self.slot, 0)
        return (dict(lock_status=status, grasp_band_status=candidate["status"], support=candidate.get("support")),
                (status, fit, pixels))


def run_open_probe(path, start, read_arm, observe, guarded_open_tick, report):
    """Execute only a pre-validated path; feedback, not a timer, certifies the stop."""
    path, start = np.asarray(path, dtype=float), np.asarray(start, dtype=float)
    if (path.ndim != 2 or path.shape[1:] != (7,) or not 2 <= len(path) <= 430
            or start.shape != (7,) or not np.isfinite(np.r_[path.ravel(), start]).all()
            or not np.array_equal(path[-2], path[-1])):
        raise ValueError("Expected a bounded stopped seven-axis route")
    def feedback():
        q = np.asarray(read_arm(), dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ObservationRejected("Invalid measured arm feedback")
        return q.copy()

    speed, accel = envelope(path, start, 20)
    if speed > .65 or accel > 1.75 or np.max(np.abs(feedback() - start)) > TRACKING_TOLERANCE_RAD:
        raise ObservationRejected("Starting state or candidate dynamics do not match")
    report.update(executed_open_ticks=0, accepted=False)

    def inspect():
        obs = observe()
        report.setdefault("observations", []).append(obs)
        if obs["lock_status"] != "observed":
            raise ObservationRejected("Continuous precontact lock lost; no further advance")
        return obs["grasp_band_status"] == "candidate_only"

    def move(q):
        guarded_open_tick(q)
        report["executed_open_ticks"] += 1

    inspect()  # No movement in an unidentified column.
    for q in path:
        move(q)
        inspect()
    consecutive = 0
    for _ in range(MAX_SETTLE_TICKS):
        before = feedback()
        move(path[-1])
        after = feedback()
        valid_band = inspect()
        speed = float(20 * np.max(np.abs(after - before)))
        error = float(np.max(np.abs(after - path[-1])))
        report.update(final_measured_speed_rad_s=speed, final_tracking_error_rad=error)
        consecutive = consecutive + 1 if (
            valid_band and speed <= SETTLE_SPEED_RAD_S and error <= TRACKING_TOLERANCE_RAD
        ) else 0
        if consecutive == 3:
            report.update(accepted=True, stable_visual_frames=3)
            return
    raise ObservationRejected("Stationary grasp band was not verified within the settle budget")


def sim_observation(env, actors, origin, lane, spec, camera_slot, probe, report):
    """Adapter for the existing strict Capture and FrameConsistentPlanner."""
    import collect_depth_grasp_pilot as sim
    import evaluate_depth_grasp_sequence as sequence
    from diagnose_depth_grasp_arrival import planner_for

    if (len(lane) != 3 or [j["row"] for j in lane] != [1, 2, 3]
            or lane[0]["actor"] != probe["actor"] or any(j["sku"] != probe["sku"] for j in lane)):
        raise ObservationRejected("Different intact first-row simulation lane")
    images, target, shelf, physics_slot, body, _, job = actors
    products = env.unwrapped.actors["products"]
    if (job != lane[0] or products[job["actor"]] is not target or int(env.unwrapped.control_freq) != 20):
        raise ObservationRejected("Did not bind the original 20 Hz simulation setup")
    inventory = sequence.FutureRows(products, lane)
    inventory.watch_after(lane, -1)
    watch = sequence.StockContacts(inventory)
    vision = ObservationVision(spec, camera_slot)
    evidence = []

    class Capture(sim.Capture):
        def monitor(self):
            super().monitor()
            inventory.check()
            watch.observe(self)

    with Capture(env, images, target, shelf, physics_slot, retain_frames=False, body_target=body) as cap:
        cap.origin = origin.copy()
        cap.register_rear(job)
        cap.strict_preparation = True
        arm_state = lambda: sim.collect.arm_state(cap.unwrapped, cap.joint_names).astype(float)
        q = lambda: arm_state()[:7]
        opened = float(arm_state()[7])
        grip = (opened - .02) / .03  # Hold the measured opening, rather than changing it to the recording.
        if not np.isfinite(grip) or not .5 <= grip <= 1.:
            raise ObservationRejected("Gripper is not already within the verified open range")
        robot = cap.unwrapped.agent.robot
        indices = {j.name: i for i, j in enumerate(robot.get_active_joints())}
        limits = sim.collect.as_numpy(robot.qlimits)[0, [indices[n] for n in cap.joint_names]]
        path = np.asarray(probe["stopped_candidate_q"], dtype=float)
        if path.ndim != 2 or path.shape[1:] != (7,) or np.any(path < limits[:, 0]) or np.any(path > limits[:, 1]):
            raise ObservationRejected("Observation route exceeds live joint limits")
        planner = planner_for(env)
        last = q()
        stock0 = inventory.reference[job["actor"]]
        report.update(actor=job["actor"], grasp_attempted=False, inventory_updated=False)

        def observe():
            frame = cap.read(np.r_[q(), grip, body, 0., 0.].astype(np.float32))
            summary, (_, _, pixels) = vision.observe(*(
                [frame[s + suffix] for s in CAMERAS]
                for suffix in ("_depth_raw_mm", "_intrinsic_cv", "_cam2world_gl")
            ))
            # Truth is retained for later scoring only. It is not used to drive or repair lock.
            evidence.append([(len(idx), int(np.count_nonzero(frame[s + "_mask"].ravel()[idx])))
                             for s, idx in zip(CAMERAS, pixels)])
            return summary

        def tick(desired):
            nonlocal last
            planner.sync_world()
            if sim.check_opening_clearance(cap, planner, grip) is not None:
                raise ObservationRejected("Current opening has a planning collision")
            sim.validate_contact_escape(planner.planner.planning_world, collision_probes(q(), last, [desired]), {})
            cap.tick(desired, grip)
            last = desired
            shift, _ = sequence.pose_delta(stock0, sequence.actor_pose(target))
            actual_base = sim.collect.get_base_pose(cap.unwrapped)
            _, yaw = sequence.pose_delta((origin[-7:-4], origin[-4:]),
                                         (np.asarray(actual_base.p), np.asarray(actual_base.q)))
            if (shift > MAX_TARGET_SHIFT_M or yaw > sequence.MAX_BASE_ROTATION_DEG or cap.contacts
                    or cap.events[-1]["held"] or cap.events[-1]["target_neighbor_contact"]
                    or abs(arm_state()[7] - opened) > .002):
                raise ObservationRejected("Open-probe physical guard stopped motion")

        try:
            run_open_probe(path, probe["start_measured_q"], q, observe, tick, report)
        finally:
            report["ground_truth_support_offline_only"] = evidence
            report["stock_guard"] = watch.report()
            report["physics_steps"] = len(cap.events)
            report["target_supported_all_views"] = bool(evidence) and all(
                any(n >= 8 for n, _ in views) and all(hit / n >= .8 for n, hit in views if n >= 8)
                for views in evidence)
            report["observation_probe_passed"] = bool(report.get("accepted") and report["target_supported_all_views"])
