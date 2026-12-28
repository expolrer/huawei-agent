"""Pilot a collision-aware repair of a learned grasp endpoint in simulation."""

import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import signal

import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import save_json
from depth_grasp_trajectory_bc import TrajectoryPolicy, TrajectoryRejected
from diagnose_depth_grasp_drift import install_trace
from diagnose_depth_grasp_matched import GuardedTrajectory, compare_commands, restore_collection_start
from evaluate_depth_grasp_dit import build_manifest, rollout
from train_depth_grasp_phase_bc import digest, read_cohort


HORIZON = 600
# Ordered small offsets in shelf (lateral, inward, up) coordinates.
OFFSETS_M = (
    (0., 0., 0.), (0., -.006, 0.), (-.006, 0., 0.), (.006, 0., 0.),
    (-.006, -.006, 0.), (.006, -.006, 0.), (0., -.012, 0.),
    (0., -.006, .006), (0., -.006, -.006), (-.012, -.006, 0.), (.012, -.006, 0.),
)
REAR_ADVANCE_M = {2: .13, 3: .07, 4: .07}


@contextmanager
def setup_rear_standoff():
    original = sim.prepare_exposed_slot

    def prepare(env, job, ref, scene):
        if job["row"] != 3:
            raise ValueError("Rear standoff is only defined for the exposed third row")
        q, base, slot = ref
        base = base.copy()
        advance = REAR_ADVANCE_M[job["level"]]
        base[1, 3] += advance
        obs, actor, shelf, target_slot, body, arrival = original(env, job, (q, base, slot), scene)
        arrival["setup_rear_advance_m"] = advance
        return obs, actor, shelf, target_slot, body, arrival

    sim.prepare_exposed_slot = prepare
    try:
        yield
    finally:
        sim.prepare_exposed_slot = original


def learned_goal(cap, policy, planner):
    b = cap.unwrapped
    start = sim.collect.arm_state(b, cap.joint_names)
    frame = {k: np.asarray([v]) for k, v in cap.read(np.r_[start, cap.body, 0., 0.]).items()}
    policy.reset()
    try:
        policy.predict(frame, None)
    except TrajectoryRejected as e:
        raise sim.Rejected(str(e)) from e
    closed = np.flatnonzero(policy.plan[:, 7] < -.5)
    if not len(closed) or closed[0] == 0:
        raise sim.Rejected("Learned grasp did not supply an approach endpoint")
    end = int(closed[0]) - 1
    pp = planner.planner
    full = sim.collect.as_numpy(b.agent.robot.get_qpos()).reshape(-1)[4:].copy()
    full[pp.move_group_joint_indices] = policy.plan[end, :7]
    pp.pinocchio_model.compute_forward_kinematics(full)
    pose = planner.world_from_plan * pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
    return start[:7], float(policy.plan[end, 7]), np.asarray(pose.p), np.asarray(pose.q)


def approach_check(env, actors, job, policy):
    obs, target, shelf, slot, body, _ = actors
    b = env.unwrapped
    with sim.Capture(env, obs, target, shelf, slot, retain_frames=False, body_target=body) as cap:
        cap.register_rear(job)
        planner = sim.FrameConsistentPlanner(env, debug=False, vis=False, print_env_info=False,
                                            verbose=False, joint_vel_limits=.9, joint_acc_limits=2.5)
        learned_goal(cap, policy, planner)
        pp = planner.planner
        world = pp.planning_world
        names = [j.name for j in b.agent.robot.get_active_joints()][4:]
        fingers = ("l_gripper_finger_joint", "r_gripper_finger_joint")
        finger_indices = [names.index(f) for f in fingers]
        full = sim.collect.as_numpy(b.agent.robot.get_qpos()).reshape(-1)[4:].copy()
        object_name = sim.collect.get_fcl_object_name(target)
        tip_links = {"l_gripper_finger_link", "r_gripper_finger_link"}
        stop = int(np.flatnonzero(policy.plan[:, 7] < -.5)[0])
        first = None
        for i, command in enumerate(policy.plan[:stop]):
            full[pp.move_group_joint_indices] = command[:7]
            full[finger_indices] = .020 + .030 * float(command[7])
            pp.robot.set_qpos(full, True)
            # Target fingertip contacts are allowed only near the end of insertion.
            overlap = {pair: depth for pair, depth in sim.contact_depths(world).items()
                       if not (i >= .85 * stop and object_name in pair and tip_links.intersection(pair))}
            if overlap:
                first = dict(step=i + 1, contacts=[dict(pair=pair, depth_m=depth)
                                                   for pair, depth in sorted(overlap.items())])
                break
        return dict(first_blocked_command=first, planned_approach_steps=stop)


def repair_approach(cap, planner, end, orient, attempts, *, retime_budget=None, close_clearance_m=0.):
    # Only plan in the collision world until an entire path has been accepted.
    for delta in OFFSETS_M:
        goal = end + cap.t[:3, :3] @ delta
        try:
            entry, insertion = sim.connected_insert(cap, planner, goal - .155 * cap.inward, goal, orient,
                                                    retime_budget=retime_budget, close_clearance_m=close_clearance_m)
        except sim.PlanningBudget:
            raise
        except ValueError as e:
            attempts.append(dict(offset_m=delta, accepted=False, reason=str(e)))
            continue
        attempts.append(dict(offset_m=delta, accepted=True, entry_steps=len(entry),
                             insertion_steps=len(insertion)))
        return goal, entry, insertion
    raise sim.Rejected("No bounded collision-free approach near the learned endpoint")


def rollout_repair(env, actors, policy, attempts, preplanned=None, guard_origin=None, record_output=None,
                   *, close_clearance_m=0.):
    obs, target, shelf, slot, body, arrival, job = actors
    result = dict(**arrival, reached_grasp=False, held_clear=False, error=None)
    with sim.Capture(env, obs, target, shelf, slot, retain_frames=record_output is not None,
                     body_target=body) as cap:
        if guard_origin is not None:
            cap.origin = guard_origin.copy()
        cap.register_rear(job)
        b = cap.unwrapped
        planner = sim.FrameConsistentPlanner(env, debug=False, vis=False, print_env_info=False,
                                            verbose=False, joint_vel_limits=.9, joint_acc_limits=2.5)

        def tick(arm, grip):
            if len(cap.events) >= HORIZON:
                raise sim.Rejected("Control-step budget exhausted")
            cap.tick(arm, grip)

        try:
            if preplanned is None:
                arm, opening, learned_end, orient = learned_goal(cap, policy, planner)
                for _ in range(12):
                    tick(arm, opening)
                signal.alarm(120)
                try:
                    goal, entry, insertion = repair_approach(cap, planner, learned_end, orient, attempts)
                finally:
                    signal.alarm(0)
            else:
                opening, learned_end, goal, entry, insertion = preplanned
            result["learned_tcp_world"] = learned_end.tolist()
            result["repaired_tcp_world"] = goal.tolist()
            for q in entry:
                tick(q, opening)
            for _ in range(12):
                tick(entry[-1], opening)
            for q in insertion:
                tick(q, opening)
            for _ in range(10):
                tick(insertion[-1], opening)
            if np.linalg.norm(sim.collect.get_tcp_pose(b).p - goal) > .02:
                raise sim.Rejected("Physical TCP missed repaired endpoint")
            cap.phase = 1
            q = sim.collect.arm_state(b, cap.joint_names)[:7]
            if close_clearance_m:
                planner.sync_world()
                sim.check_close_clearance(cap, planner, q, close_clearance_m)
            for g in np.linspace(opening, -1., 12):
                tick(q, float(g))
            for _ in range(14):
                tick(q, -1.)
            result["reached_grasp"] = len(cap.events) >= 6 and all(e["held"] for e in cap.events[-6:])
            if not result["reached_grasp"]:
                raise sim.Rejected("Repaired approach did not achieve six steps of stable grasp")
            cap.phase = 2
            # Geometry-assisted retreat uses the current simulator attachment.
            planner.sync_world()
            pp = planner.planner
            world = pp.planning_world
            name = sim.collect.get_fcl_object_name(cap.actor)
            world.attach_object(name, pp.robot.get_name(), pp.move_group_link_id,
                                ["gripper_link", "l_gripper_finger_link", "r_gripper_finger_link"])
            if not world.is_object_attached(name):
                raise sim.Rejected("Collision model did not attach the grasped object")
            planner.tracked_actor, planner.tracked_object_name = cap.actor, name
            tcp = sim.collect.get_tcp_pose(b)
            distance = max(.10, .035 - cap.events[-1]["clearance_m"])
            for p in (tcp.p - .035 * cap.inward + [0., 0., .005],
                      tcp.p - distance * cap.inward + [0., 0., .016]):
                signal.alarm(45)
                try:
                    path = sim.path_for(cap, planner, sim.sapien.Pose(p=p, q=tcp.q), escape=True)
                finally:
                    signal.alarm(0)
                for command in path:
                    tick(command, -1.)
                for _ in range(10):
                    tick(path[-1], -1.)
                if np.linalg.norm(sim.collect.get_tcp_pose(b).p - p) > .02:
                    raise sim.Rejected("Physical TCP missed repaired exit waypoint")
            q = sim.collect.arm_state(b, cap.joint_names)[:7]
            if record_output is not None:
                cap.phase = 3
            for _ in range(6):
                tick(q, -1.)
            result["held_clear"] = all(e["held"] and e["clearance_m"] >= .017
                                       and not e["target_neighbor_contact"] for e in cap.events[-6:])
            if not result["held_clear"]:
                raise sim.Rejected("No six-step verified clearance at end of retreat")
            if record_output is not None:
                result["recording"] = sim.persist(cap, job, record_output)
        except sim.Rejected as e:
            result["error"] = str(e)
        result.update(steps=len(cap.trace), max_base_drift_m=cap.max_base_drift,
                      max_lift_drift_m=cap.max_lift_drift, forbidden_contacts=sorted(cap.contacts))
    return result


def main(run, model, output, case_id, nominal=False, rear_standoff=False):
    data = run / "verified_pilot50/verified_episodes"
    tr, va = read_cohort(data)
    rows = {r["job"]["id"]: r for r in tr + va}
    selected = [rows[case_id]] if case_id is not None else va
    if rear_standoff:
        selected = [row for row in selected if row["job"]["row"] == 3]
    scene_dir = Path(sim.SCENE_ROOT)
    scene = json.loads((scene_dir / "manifest.json").read_text())
    manifest = build_manifest(scene)
    nominal_jobs = {j["actor"]: j for j in manifest["jobs"] if not any(j["errors"])}
    output.mkdir()
    save_json(output / "protocol.json", dict(
        experiment=("sim_geometry_assisted_corridor_pilot_v1" if case_id is not None
                    else "sim_geometry_checked_trajectory_holdout_v1"), hardware_deployment_ready=False,
        candidate_sha256=digest(model), uses_simulator_collision_geometry=True,
        uses_simulator_attachment_for_retreat=True, uses_recorded_actions_for_control=False,
        base_drive="collection",
        start_mode="rear_standoff_by_level" if rear_standoff else "nominal" if nominal else "restore_collection",
        rear_advance_m=REAR_ADVANCE_M if rear_standoff else None,
        selected_ids=[row["job"]["id"] for row in selected],
        nominal_jobs=[nominal_jobs[r["job"]["actor"]] for r in selected] if nominal else [],
        control_horizon=HORIZON, offsets_m=OFFSETS_M))
    trace = install_trace()
    sim.initialize_sim()
    signal.signal(signal.SIGALRM, sim.planning_timeout)
    if hasattr(sim.mplib, "set_global_seed"):
        sim.mplib.set_global_seed(20261115)
    ref = sim.reconstruct_reference()
    policy = GuardedTrajectory(model)
    controls = dict(manifest["control"], control_hz=20)
    results = []
    with sim.extended_lift():
        env = sim.get_env(scene_dir / "scene")
        try:
            for row in selected:
                job = row["job"]
                job_id = job["id"]
                checks, attempts = [], []
                if nominal:
                    job = nominal_jobs[job["actor"]]
                    ep = None
                    setup = setup_rear_standoff() if rear_standoff else nullcontext()
                else:
                    job = dict(job, rollout_seed=180000 + job_id)
                    with np.load(data / row["file"], allow_pickle=False) as f:
                        ep = {k: f[k] for k in ("state", "action", "phase", "head_mask",
                                                "slot_in_arm", "head_depth_raw_mm")}
                    setup = restore_collection_start(env, sim, ref, row, data, rows, ep, checks, base_hold=False)
                with setup:
                    actors = sim.prepare_exposed_slot(env, job, ref, scene)
                    preflight = approach_check(env, actors, job, policy) if case_id is None else None
                    assisted = preflight is None or preflight["first_blocked_command"] is not None
                    if assisted:
                        result = rollout_repair(env, (*actors, job), policy, attempts)
                    else:
                        policy.reset()
                        result = rollout(sim, env, policy, job, ref, scene, controls)
                if ep is not None:
                    result.update(compare_commands(trace, ep), initial_check=checks[-1])
                result.update(id=job_id, sku=job["sku"],
                              approach_collision_check=preflight, used_geometry_repair=assisted,
                              planner_attempts=attempts)
                save_json(output / f"{job_id:03d}.json", dict(result=result, frames=trace))
                results.append(result)
                save_json(output / "summary.json", results)
                print("RESULT", json.dumps(result), flush=True)
        finally:
            env.close()
    save_json(output / "finished.json", dict(cases=len(results)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case", type=int)
    selection.add_argument("--holdout", action="store_true")
    selection.add_argument("--nominal-holdout", action="store_true")
    selection.add_argument("--rear-standoff", action="store_true")
    a = p.parse_args()
    main(a.run, a.model, a.output, a.case, a.nominal_holdout or a.rear_standoff, a.rear_standoff)
