"""Camera depth control for one pick at a calibrated inclined-shelf stop."""

import numpy as np

from depth_grasp_frontlock import rays
from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_frontlock_mask import visible_mask
from depth_grasp_guarded_frontlock import GuardedFrontLock
from depth_grasp_normal_frontlock import surfels
from depth_grasp_visual_pregrasp import measured_pixels_in_slot, pregrasp_candidate


CAMERAS = ("head", "wrist")
CLOSE_CLEARANCE_M = .003


def calibrated_stop(tray):
    nominal = np.eye(4)
    if hasattr(tray, "dock_z"):
        nominal[:3, 3] = (tray.x, tray.stop_y, tray.dock_z)
    else:
        nominal[:3, :3] = tray.R
        lip_z = tray.anchor[2] + (tray.stop_y - tray.anchor[1]) * tray.R[2, 1] / tray.R[1, 1]
        nominal[:3, 3] = (tray.x, tray.stop_y, lip_z)
    return tray.frame @ nominal


class PickVision:
    def __init__(self, job, stop):
        extent = np.asarray(job["collision_max_m"]) - np.asarray(job["collision_min_m"])
        self.envelope = SlotEnvelope(float(np.mean(extent[:2])), .003)
        self.height = float(extent[2])
        self.stop = stop
        self.tracker = GuardedFrontLock(self.envelope, self.height, 0)
        self.latest_views = None

    def read(self, frame):
        depths = [frame[k + "_depth_raw_mm"] for k in CAMERAS]
        poses = [frame[k + "_cam2world_gl"] for k in CAMERAS]
        directions = [rays(d.shape, frame[k + "_intrinsic_cv"]) for k, d in zip(CAMERAS, depths)]
        self.latest_views = list(zip(depths, directions, poses))
        status, fit, pixels = self.tracker.observe(depths, directions, poses, self.stop)
        if status != "observed":
            return dict(lock=status, status=status)
        points = []
        for d, k, t, idx in zip(depths, directions, poses, pixels):
            mask = visible_mask(d, k, t, self.stop, fit, idx, self.envelope.diameter_m, self.height)
            points.append(measured_pixels_in_slot(d, k, np.flatnonzero(mask), t, self.stop))
        result = pregrasp_candidate(self.envelope, self.height, fit, points, self.stop, 0)
        return dict(result, lock=status, fit=np.asarray(fit).tolist())

    def confirm_fit(self, fit):
        """Verify a proposed center against fresh raw depth and measured normals."""
        x, y, radius = fit
        span = radius + .012
        bounds = (np.array([x-span, y-span, .009]), np.array([x+span, y+span, self.height+.025]))
        supported = []
        for depth, direction, pose in self.latest_views:
            points, normals, pixels = surfels(depth, direction, pose, self.stop, bounds)
            delta = points[:, :2] - fit[:2]
            distance = np.linalg.norm(delta, axis=1)
            ring = (abs(distance - radius) <= .004) & ((delta * normals).sum(axis=1) >= .92 * distance)
            mask = visible_mask(depth, direction, pose, self.stop, fit, pixels[ring],
                                self.envelope.diameter_m, self.height)
            supported.append(measured_pixels_in_slot(depth, direction, np.flatnonzero(mask), pose, self.stop))
        result = pregrasp_candidate(self.envelope, self.height, fit, supported, self.stop, 0)
        if result["status"] == "grasp_band_unobserved" and all(
                view["below"] >= 2 and view["above"] >= 2 for view in result["support"]):
            # Both cameras independently observe the band. Count distinct
            # world points once when neither camera alone covers the band.
            cloud = np.concatenate(supported)
            _, indices = np.unique(np.floor(cloud / .003).astype(int), axis=0, return_index=True)
            fused = pregrasp_candidate(self.envelope, self.height, fit,
                                       [cloud[indices], np.empty((0, 3))], self.stop, 0)
            fused["per_view_support"] = result["support"]
            fused["fused_unique_points"] = len(indices)
            result = fused
        return dict(result, fit=np.asarray(fit).tolist())


def lift_and_withdraw(sim, cap, planner, target, forward, up, audit):
    """Lift above the stop, then verify a continuously held physical exit."""
    audit["withdrawal_step"] = "lift_from_support"
    cap.phase = 2
    planner.sync_world()
    world = planner.planner.planning_world
    name = sim.collect.get_fcl_object_name(target)
    world.attach_object(name, planner.planner.robot.get_name(), planner.planner.move_group_link_id,
                        ["gripper_link", "l_gripper_finger_link", "r_gripper_finger_link"])
    planner.tracked_actor, planner.tracked_object_name = target, name
    if not world.is_object_attached(name):
        raise sim.Rejected("Held-object collision attachment is missing")
    b = cap.unwrapped
    tcp = sim.collect.get_tcp_pose(b)
    distance = max(.10, .035 - cap.events[-1]["clearance_m"])
    lift_goal = lift_path = None
    audit["lift_plan_rejections"] = []
    lift_options = ((.021, 0.), (.030, 0.), (.041, 0.))
    if getattr(cap, "front_support_name", None) == "feed_ramp":
        lift_options = ((.015, .035), (.012, .026), (.018, .042), (.010, .018), *lift_options)
    for height, outward in lift_options:
        candidate = tcp.p + height * up - outward * forward
        try:
            lift_path = sim.go(cap, planner, candidate, tcp.q, -1., escape=True, execute=False)
        except sim.PlanningBudget:
            raise
        except ValueError as exc:
            audit["lift_plan_rejections"].append(dict(height_m=height, outward_m=outward, error=str(exc)))
            continue
        lift_goal = candidate
        audit["planned_clearance_lift_m"] = height
        audit["planned_lift_outward_m"] = outward
        break
    if lift_path is None:
        raise sim.Rejected("No guarded vertical lift above the stop")
    for q in lift_path:
        cap.tick(q, -1.)
    for _ in range(10):
        cap.tick(lift_path[-1], -1.)
    if np.linalg.norm(sim.collect.get_tcp_pose(b).p - lift_goal) > .010:
        raise sim.Rejected("Measured TCP failed to lift clear of the stop")
    audit["withdrawal_step"] = "translate_above_stop"
    sim.go(cap, planner, lift_goal - (.045 - outward) * forward, tcp.q, -1., escape=True)
    sim.go(cap, planner, lift_goal - (distance - outward) * forward, tcp.q, -1., escape=True)
    audit["exit_feedback_adjustments_m"] = []
    for attempt in range(3):
        stopped = sim.collect.arm_state(b, cap.joint_names)[:7].astype(float)
        for _ in range(6):
            cap.tick(stopped, -1.)
        final = cap.events[-6:]
        if all(e["held"] and not e["target_neighbor_contact"] and e["clearance_m"] >= .017 for e in final):
            break
        if attempt == 2 or not all(e["held"] and not e["target_neighbor_contact"] for e in final):
            break
        # Plan one more bounded outward motion from the measured stop if the
        # previous waypoint did not leave enough clearance even with stable grip.
        minimum = min(e["clearance_m"] for e in final)
        if minimum >= .017:
            break
        extra = float(np.clip(.030 - minimum, .008, .045))
        current = sim.collect.get_tcp_pose(b)
        sim.go(cap, planner, current.p - extra * forward, current.q, -1., escape=True)
        audit["exit_feedback_adjustments_m"].append(extra)
    sim.verify_held_exit(cap)
    cap.phase = 3
    audit["minimum_final_clearance_m"] = min(e["clearance_m"] for e in cap.events[-6:])


def visual_pick(sim, env, actors, origin, tray, *, profile="observe", stop_at_pregrasp=False,
                stop_before_close=False):
    from diagnose_depth_grasp_arrival import planner_for

    obs, target, shelf, physics_slot, body, _, job = actors
    stop = calibrated_stop(tray)
    vision = PickVision(job, stop)
    # The ramp aligns the body fit, while the approach clears the stop along the shelf plane.
    forward, closing, up = (tray.frame[:3, i] for i in (1, 0, 2))
    audit = dict(candidates=[], plan_rejections=[], close_issued=False)
    state = dict(reached_grasp=False, held_clear=False, error=None, visual=audit)
    with sim.Capture(env, obs, target, shelf, physics_slot, retain_frames=False, body_target=body) as cap:
        cap.origin = origin.copy()
        cap.register_rear(job)
        b = cap.unwrapped
        planner = planner_for(env)

        def arm():
            return sim.collect.arm_state(b, cap.joint_names)[:7].astype(float)

        def image():
            frame = cap.read(np.r_[arm(), aperture, body, 0., 0.])
            candidate = vision.read(frame)
            audit["candidates"].append(candidate)
            return candidate

        aperture = float(np.clip(((vision.envelope.diameter_m + .012) * .5 - .020) / .030, .5, 1.))
        audit["aperture_command"] = aperture
        cap.strict_preparation = True
        stage = "initial_observation"
        try:
            initial = image()
            incline_at_stop = not hasattr(tray, "dock_z")
            if profile == "observe" and (incline_at_stop or initial["status"] != "candidate_only"):
                stage = "outside_observation_pose"
                # Set the wrist orientation outside the lip before attempting a local insertion.
                lateral = initial["fit"][0] if "fit" in initial else 0.
                planner.sync_world()
                if sim.check_opening_clearance(cap, planner, aperture) is not None:
                    raise sim.Rejected("Opening sweep at the observation start is occupied")
                for _ in range(12):
                    cap.tick(arm(), aperture)
                audit["observation_plan_rejections"] = []
                viewpoints = ((.130, .025, 0.), (.105, .018, 0.),
                              (.165, .040, 0.), (.125, .060, -.12), (.125, .007, .12))
                for setback, height, tilt in viewpoints:
                    axis = np.cos(tilt) * forward + np.sin(tilt) * up
                    waypoint = (stop[:3, 3] + lateral * closing - setback * forward
                                + (vision.height * .43 + height) * up)
                    attitude = b.agent.build_grasp_pose(axis, closing, waypoint).q
                    try:
                        observe_path = sim.go(cap, planner, waypoint, attitude, aperture, execute=False)
                    except sim.PlanningBudget:
                        raise
                    except ValueError as exc:
                        audit["observation_plan_rejections"].append(dict(
                            setback_m=setback, height_m=height, tilt=tilt, error=str(exc)))
                        if initial["status"] == "candidate_only":
                            break
                        continue
                    for q in observe_path:
                        cap.tick(q, aperture)
                    for _ in range(10):
                        cap.tick(observe_path[-1], aperture)
                    initial = image()
                    if initial["status"] == "candidate_only":
                        break
            if initial["status"] != "candidate_only":
                raise sim.Rejected("No supported front grasp band: " + initial["status"])

            stage = "opening_and_approach"
            planner.sync_world()
            if sim.check_opening_clearance(cap, planner, aperture) is not None:
                raise sim.Rejected("Opening sweep is occupied")
            for _ in range(12):
                cap.tick(arm(), aperture)
            fit = image()
            if fit["status"] != "candidate_only":
                raise sim.Rejected("Grasp band changed after finger opening: " + fit["status"])
            if incline_at_stop:
                approaches = ((0., 0., .090, 0.), (0., .18, .090, 0.), (0., .36, .090, 0.),
                              (0., .18, .080, .008), (-.12, .18, .080, .008),
                              (.12, .18, .080, .008), (0., .36, .080, .008))
            else:
                approaches = ((0., 0., .155, 0.), (0., .18, .155, 0.), (-.16, .18, .155, 0.),
                              (.16, .18, .155, 0.), (0., .36, .155, 0.),
                              (0., .18, .112, .005), (-.15, .18, .112, .005),
                              (.15, .18, .112, .005), (0., .12, .097, .010))
            audit["pregrasp_replans"] = []
            fit_history = []
            consensus = None
            for attempt in range(4):
                insert_nominal = np.asarray(fit["insertion_world_m"])
                chosen = None
                for tilt, extra, insert_length, raise_m in approaches:
                    end = insert_nominal + extra * fit["fit"][2] * forward + raise_m * up
                    pre = end - insert_length * forward
                    axis = np.cos(tilt) * forward + np.sin(tilt) * up
                    orientation = b.agent.build_grasp_pose(axis, closing, end).q
                    try:
                        entry, insertion = sim.connected_insert(cap, planner, pre, end, orientation,
                                                                 retime_budget=430,
                                                                 close_clearance_m=CLOSE_CLEARANCE_M)
                    except sim.PlanningBudget:
                        raise
                    except ValueError as exc:
                        audit["plan_rejections"].append(dict(tilt=tilt, depth_adjustment=extra, raised_m=raise_m, error=str(exc)))
                        continue
                    chosen = (pre, end, orientation, entry, insertion)
                    audit.update(tilt=tilt, depth_adjustment=extra, endpoint_m=end.tolist(), insertion_length_m=insert_length)
                    break
                if chosen is None:
                    raise sim.Rejected("No collision-free camera-derived approach and insertion")
                pre, end, orientation, entry, insertion = chosen
                for q in entry:
                    cap.tick(q, aperture)
                for _ in range(10):
                    cap.tick(entry[-1], aperture)
                live = image()
                if live["status"] != "candidate_only":
                    raise sim.Rejected("Front lock lost at pregrasp: " + live["status"])
                fit_change = float(np.linalg.norm(np.asarray(live["fit"][:2]) - fit["fit"][:2]))
                if fit_change <= .012:
                    break
                audit["pregrasp_replans"].append(dict(old_fit=fit["fit"], new_fit=live["fit"],
                                                      center_change_m=fit_change))
                if consensus is not None:
                    # Reconfirm the same center from the new pose. The tracker
                    # still has to observe the front item before this check.
                    confirmed = vision.confirm_fit(consensus)
                    audit["consensus_final_check"] = confirmed
                    if confirmed["status"] == "candidate_only":
                        break
                    raise sim.Rejected("Camera consensus lost support at the revised pregrasp")
                fit_history.append(live["fit"])
                if attempt == 2:
                    consensus = np.median(fit_history, axis=0)
                    fit = vision.confirm_fit(consensus)
                    audit["consensus_candidate"] = fit
                    if fit["status"] != "candidate_only":
                        raise sim.Rejected("Updated camera grasp centers disagree and lack common raw-depth support")
                else:
                    fit = live
            else:
                raise sim.Rejected("Updated camera grasp center did not stabilize at pregrasp")
            if stop_at_pregrasp:
                audit.update(terminal_stage="pregrasp", pregrasp_ticks=len(cap.events))
                return dict(state, staged_observation=cap.obs)
            stage = "insertion"
            cap.strict_preparation = False
            for q in insertion:
                cap.tick(q, aperture)
            for _ in range(10):
                cap.tick(insertion[-1], aperture)
            gap = float(np.linalg.norm(sim.collect.get_tcp_pose(b).p - end))
            audit["tcp_end_error_m"] = gap
            if gap > .012:
                raise sim.Rejected("Measured TCP did not reach the vision insertion endpoint")
            planner.sync_world()
            sim.check_close_clearance(cap, planner, arm(), CLOSE_CLEARANCE_M)

            if stop_before_close:
                live = image()
                if live["status"] != "candidate_only":
                    raise sim.Rejected("Target lost from camera before DiT closure: " + live["status"])
                audit.update(terminal_stage="preclose", preclose_ticks=len(cap.events))
                return dict(state, staged_observation=cap.obs)

            stage = "closure"
            cap.phase = 1
            where = arm()
            audit["close_issued"] = True
            for _ in range(14):
                cap.tick(where, -1.)
            if not all(e["held"] for e in cap.events[-6:]):
                raise sim.Rejected("Closing did not produce six consecutive physical holds")
            state["reached_grasp"] = True

            stage = "withdrawal"
            lift_and_withdraw(sim, cap, planner, target, forward, up, audit)
            state["held_clear"] = True
        except ValueError as exc:
            state["error"] = f"{stage}: {exc}"
        state["end_reason"] = "held_clear" if state["held_clear"] else "guard_rejected"
        audit["terminal_stage"] = stage
        audit["forbidden_contacts"] = sorted(cap.contacts)
        return state
