"""Select a guarded third-row starting configuration before simulated grasping."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import signal

import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import save_json
from diagnose_depth_grasp_corridor import approach_check, learned_goal, repair_approach, rollout_repair
from diagnose_depth_grasp_drift import install_trace
from diagnose_depth_grasp_matched import GuardedTrajectory
from evaluate_depth_grasp_dit import build_manifest, rollout
from train_depth_grasp_phase_bc import digest, read_cohort


# Shelf lateral, inward, lift trim in metres, and whether to use the train-only tuck.
NOMINAL = (0., 0., 0., False)
SETUPS = {
    2: (NOMINAL, (0., .12, -.008, False), (-.008, .12, -.008, False),
        (.008, .12, -.008, False), (0., .12, -.016, False), (0., .10, -.016, False),
        (0., .13, -.016, False), (-.008, .13, -.016, False), (.008, .13, -.016, False)),
    3: (NOMINAL, (0., .07, 0., True), (.008, .07, 0., True), (-.008, .07, 0., True),
        (0., .08, 0., True), (.008, .08, 0., True), (-.008, .08, 0., True),
        (0., .07, .008, True), (0., .07, -.008, True)),
    4: (NOMINAL, (0., .04, 0., False), (0., .07, 0., False),
        (0., .07, -.008, True), (.008, .07, -.008, True), (-.008, .07, -.008, True)),
}
HIGH_BRANCHES = ((-.36, .57, -.87), (-.36, .68, -.87), (-.36, .79, -.87),
                 (-.36, .79, -.68), (-.55, .79, -.87))
HIGH_INSERTION_CLEARANCE_M = .003
HIGH_ROLL_VARIANTS = (-.18,.18,-.32,.32)


def training_tuck(data, train):
    examples = []
    for row in train:
        job = row["job"]
        if (job["level"], job["row"]) == (3, 3):
            with np.load(data / row["file"], allow_pickle=False) as ep:
                if ep["phase"][24] != 0:
                    raise ValueError("Tuck reference must be in the approach phase")
                examples.append((job["id"], ep["state"][24, :7]))
    ids, q = zip(*examples)
    q = np.asarray(q)
    medoid = int(np.argmin(np.linalg.norm(q[:, None, :] - q[None, :, :], axis=-1).sum(1)))
    return int(ids[medoid]), q[medoid].copy()


def planner_for(env):
    return sim.FrameConsistentPlanner(env, debug=False, vis=False, print_env_info=False,
                                     verbose=False, joint_vel_limits=.9, joint_acc_limits=2.5)


def transformed_setup(env, ref, job, setup, tucked):
    q, base, slot = ref
    q, base = q.copy(), base.copy()
    lateral, advance, lift, use_tuck = setup
    base[0, 3] += lateral
    base[1, 3] += advance
    if use_tuck:
        b = env.unwrapped
        names = [joint.name for joint in b.agent.robot.get_active_joints()]
        q[0, [names.index(n) for n in sim.collect.arm_joint_names(b)]] = tucked
    next_job = dict(job)
    next_job["errors"] = list(job["errors"])
    next_job["errors"][3] += lift
    return (q, base, slot), next_job


opening_conflict = sim.check_opening_clearance


def retracted_arm(cap, planner, opening, audit):
    # A collision-free articulation at the simulated start, not a path through
    # a colliding reset pose. Physical navigation to that pose is not evaluated.
    b = cap.unwrapped
    robot = b.agent.robot
    pp = planner.planner
    names = [joint.name for joint in robot.get_active_joints()]
    fingers = [names.index(n) - 4 for n in ("l_gripper_finger_joint", "r_gripper_finger_joint")]
    arm_indices = np.asarray(pp.move_group_joint_indices)
    if [names[i + 4] for i in arm_indices] != cap.joint_names:
        raise ValueError("Planner group ordering does not match simulated arm joints")
    original = sim.collect.as_numpy(robot.get_qpos()).copy()
    full = original.reshape(-1)[4:].copy()
    mask = np.ones(len(full), dtype=bool)
    mask[arm_indices] = False
    tcp = sim.collect.get_tcp_pose(b)
    depth = float((tcp.p - cap.t[:3, 3]) @ cap.inward)
    audit["retracted_arm_probes"] = []
    for margin, rise in ((.10, 0.), (.16, 0.), (.10, .035), (.16, .035)):
        goal_p = tcp.p - max(.05, depth - cap.front + margin) * cap.inward + [0., 0., rise]
        goal = planner._transform_pose_for_planning(sim.sapien.Pose(p=goal_p, q=tcp.q))
        fixed = full.copy()
        fixed[fingers] = .02 + .03 * opening
        status, solution = pp.IK(sim.mplib.Pose(p=goal.p, q=goal.q), fixed, mask,
                                 n_init_qpos=18, return_closest=True)
        report = dict(margin_m=margin, rise_m=rise, ik_status=str(status))
        audit["retracted_arm_probes"].append(report)
        if status != "Success":
            continue
        requested = original.copy()
        requested[0, arm_indices + 4] = solution[arm_indices]
        robot.set_qpos(requested)
        planner.sync_world()
        report["opening_check"] = opening_conflict(cap, planner, opening)
        if report["opening_check"] is None:
            robot.set_qvel(np.zeros_like(requested))
            audit["retracted_arm_used"] = True
            return True
        robot.set_qpos(original)
        planner.sync_world()
    return False


@contextmanager
def reuse_prepared(actors, job):
    original = sim.prepare_exposed_slot

    def prepare(env, requested, ref, scene):
        if requested["actor"] != job["actor"]:
            raise ValueError("Prepared environment does not match the requested actor")
        return actors[:-1]

    sim.prepare_exposed_slot = prepare
    try:
        yield
    finally:
        sim.prepare_exposed_slot = original


def nominal_endpoints(cap, points, target_aware=False):
    # Simulator geometry only; shared target-centred backups from the collector.
    lo, hi = points.min(0), points.max(0)
    center = (lo + hi) * .5
    center[2] = lo[2] + .43 * (hi[2] - lo[2])
    angles = [(0., 0.), (0., -.16), (0., .16)]
    if target_aware:
        angles.extend((yaw, 0.) for yaw in (-.18, .18, -.33, .33))
    for yaw, angle in angles:
        forward = np.cos(yaw) * cap.inward + np.sin(yaw) * cap.t[:3, 0]
        closing = np.cross(forward, [0., 0., 1.])
        radius = .5 * np.ptp(points @ forward)
        vec = np.cos(angle) * forward + np.array([0., 0., np.sin(angle)])
        for ratio in (-.76, -.58, -.40):
            end = center + forward * radius * ratio
            orient = cap.unwrapped.agent.build_grasp_pose(vec, closing, end).q
            yield yaw, angle, ratio, end, orient, forward


def rolled_high_plan(cap,planner,points,audit,close_clearance_m):
    if close_clearance_m < HIGH_INSERTION_CLEARANCE_M:
        raise ValueError("Rolled closure requires full clearance checks")
    low,high=points.min(0),points.max(0)
    normal=cap.inward
    side=np.cross(normal,[0.,0.,1.])
    radius=.5*np.ptp(points@normal)
    audit["high_entry_plans"]=plans=[]
    signal.alarm(45)
    try:
        for pitch in (-.55,-.36):
            approach=np.cos(pitch)*normal+[0.,0.,np.sin(pitch)]
            orthogonal=np.cross(approach,side)
            for height in (.79,.68,.86):
                end=(low+high)*.5-.87*radius*normal
                end[2]=low[2]+height*(high[2]-low[2])
                for roll in HIGH_ROLL_VARIANTS:
                    closing=np.cos(roll)*side+np.sin(roll)*orthogonal
                    record=dict(pitch=pitch,height=height,inset=-.87,roll_rad=roll)
                    span=float(np.ptp(points@closing))
                    if span>.094:
                        plans.append(dict(record,accepted=False,error="Projected target exceeds the usable jaw opening",
                                          projected_span_m=span))
                        continue
                    orientation=cap.unwrapped.agent.build_grasp_pose(approach,closing,end).q
                    try:
                        entry,insert=sim.connected_insert(cap,planner,end-.155*approach,end,orientation,
                            retime_budget=430,min_clearance_m=HIGH_INSERTION_CLEARANCE_M,
                            close_clearance_m=close_clearance_m)
                    except sim.PlanningBudget:
                        raise
                    except ValueError as e:
                        plans.append(dict(record,accepted=False,error=str(e)))
                        continue
                    plans.append(dict(record,accepted=True,entry_steps=len(entry),insert_steps=len(insert)))
                    audit["plan_source"]="high_target_geometry_rolled_jaws"
                    return end,end,entry,insert
    finally:
        signal.alarm(0)
    raise sim.Rejected("No rolled-jaw high approach passed all grasp and collision probes")


def find_plan(cap, planner, policy, points, audit, target_aware=False, high_entry=False, *, retime_budget=None,
              close_clearance_m=0.,roll_rescue=False):
    learned = None
    planner.sync_world()
    if roll_rescue:
        return rolled_high_plan(cap,planner,points,audit,close_clearance_m)
    signal.alarm(24)
    try:
        if policy is None:
            raise sim.Rejected("Collection geometry mode does not use a learned endpoint")
        _, _, learned, orientation = learned_goal(cap, policy, planner)
        if target_aware:
            reference_goals = [x[3] for x in nominal_endpoints(cap, points)]
            delta = (learned - np.asarray(reference_goals)) @ cap.t[:3, :3]
            index = int(np.linalg.norm(delta, axis=1).argmin())
            audit["learned_endpoint_offset_from_target_m"] = delta[index].tolist()
            if not np.any(np.all(np.abs(delta) <= [.022, .027, .033], axis=1)):
                raise sim.Rejected("Learned closure pose is outside the target capture envelope")
        end, entry, insert = repair_approach(cap, planner, learned, orientation, audit["learned_plans"],
                                             retime_budget=retime_budget, close_clearance_m=close_clearance_m)
        audit["plan_source"] = "learned_endpoint"
        return learned, end, entry, insert
    except sim.Rejected as e:
        audit["learned_error"] = str(e)
    finally:
        signal.alarm(0)
    signal.alarm(24)
    try:
        for yaw, angle, ratio, end, orient, forward in nominal_endpoints(cap, points, target_aware):
            record = dict(yaw=yaw, angle=angle, ratio=ratio)
            try:
                entry, insert = sim.connected_insert(cap, planner, end - .155 * forward, end, orient,
                                                    retime_budget=retime_budget, close_clearance_m=close_clearance_m)
                audit["geometry_plans"].append(dict(record, accepted=True))
                audit["plan_source"] = "target_geometry"
                return learned if learned is not None else end, end, entry, insert
            except sim.PlanningBudget as e:
                audit["geometry_plans"].append(dict(record, accepted=False, error=str(e)))
                break
            except ValueError as e:
                audit["geometry_plans"].append(dict(record, accepted=False, error=str(e)))
    finally:
        signal.alarm(0)
    if high_entry:
        low, high = points.min(0), points.max(0)
        forward = cap.inward
        side = np.cross(forward, [0., 0., 1.])
        radius = .5 * np.ptp(points @ forward)
        audit["high_entry_plans"] = []
        signal.alarm(30)
        try:
            for pitch, height, inset in HIGH_BRANCHES:
                end = (low + high) * .5 + inset * radius * forward
                end[2] = low[2] + height * (high[2] - low[2])
                vector = np.cos(pitch) * forward + [0., 0., np.sin(pitch)]
                orientation = cap.unwrapped.agent.build_grasp_pose(vector, side, end).q
                record = dict(pitch=pitch, height=height, inset=inset)
                try:
                    entry, insert = sim.connected_insert(
                        cap, planner, end - .155 * vector, end, orientation, retime_budget=430,
                        min_clearance_m=HIGH_INSERTION_CLEARANCE_M, close_clearance_m=close_clearance_m)
                except sim.ClosingClearanceRejected as e:
                    audit["high_entry_plans"].append(dict(record,accepted=False,error=str(e),nearest=e.obstacle))
                    if e.away_world is None:
                        continue
                    for distance in (.004,.007,.010):
                        shift=distance*e.away_world
                        shifted=end+shift
                        retry=dict(record,offset_world_m=shift.tolist(),nearest=e.obstacle)
                        try:
                            entry,insert=sim.connected_insert(
                                cap,planner,shifted-.155*vector,shifted,orientation,retime_budget=430,
                                min_clearance_m=HIGH_INSERTION_CLEARANCE_M,close_clearance_m=close_clearance_m)
                        except sim.PlanningBudget:
                            raise
                        except ValueError as err:
                            audit["high_entry_plans"].append(dict(retry,accepted=False,error=str(err)))
                            continue
                        audit["high_entry_plans"].append(dict(retry,accepted=True,entry_steps=len(entry),
                                                             insert_steps=len(insert)))
                        audit["plan_source"]="high_target_geometry_away_from_nearest_obstacle"
                        return learned if learned is not None else shifted,shifted,entry,insert
                    continue
                except sim.PlanningBudget as e:
                    audit["high_entry_plans"].append(dict(record, accepted=False, error=str(e)))
                    break
                except ValueError as e:
                    audit["high_entry_plans"].append(dict(record, accepted=False, error=str(e)))
                    continue
                audit["high_entry_plans"].append(dict(record, accepted=True, entry_steps=len(entry),
                                                      insert_steps=len(insert)))
                audit["plan_source"] = "high_target_geometry"
                return learned if learned is not None else end, end, entry, insert
        finally:
            signal.alarm(0)
    raise sim.Rejected("No feasible approach from this starting configuration")


def select_setup(env, ref, scene, job, policy, tucked, audits, retract=False, target_aware=False,
                 high_entry=False, allow_raw=True, *, retime_budget=None):
    for setup in SETUPS[job["level"]]:
        sampled_ref, new_job = transformed_setup(env, ref, job, setup, tucked)
        # Do not issue even the settle commands before the opening sweep passes.
        obs, target, shelf, slot, body, arrival = sim.prepare_exposed_slot(
            env, new_job, sampled_ref, scene, settle_steps=0
        )
        audit = dict(setup=setup, accepted=False, opening_check=None, guarded_ticks=0,
                     learned_plans=[], geometry_plans=[])
        audits.append(audit)
        with sim.Capture(env, obs, target, shelf, slot, retain_frames=False, body_target=body) as cap:
            cap.register_rear(job)
            cap.strict_preparation = True
            points = sim.cloud(target)
            opening = sim.aperture_for(points, np.cross(cap.inward, [0., 0., 1.]))
            planner = planner_for(env)
            audit["opening_check"] = opening_conflict(cap, planner, opening)
            if audit["opening_check"] is not None:
                if not retract:
                    continue
                signal.alarm(18)
                try:
                    if not retracted_arm(cap, planner, opening, audit):
                        continue
                except sim.PlanningBudget as e:
                    audit["retracted_arm_error"] = str(e)
                    continue
                finally:
                    signal.alarm(0)
            q = sim.collect.arm_state(env.unwrapped, cap.joint_names)[:7]
            try:
                for _ in range(15):
                    audit["guarded_ticks"] += 1
                    cap.tick(q, opening)
            except sim.Rejected as e:
                audit["physical_rejection"] = str(e)
                raise
            audit["setup_base_drift_m"] = cap.max_base_drift
            audit["setup_lift_drift_m"] = cap.max_lift_drift
            try:
                learned, goal, entry, insertion = find_plan(
                    cap, planner, policy, sim.cloud(target), audit, target_aware,
                    high_entry and job["row"] == 3 and bool(audit.get("retracted_arm_used")),
                    retime_budget=retime_budget)
            except sim.Rejected as e:
                audit["path_rejection"] = str(e)
                continue
            arrival.update(
                setup=setup, setup_base_drift_m=cap.max_base_drift, setup_lift_drift_m=cap.max_lift_drift,
                realized_initial_lift_m=float(sim.collect.fixed_body_state(env.unwrapped)[2]),
                realized_base_in_shelf=np.linalg.solve(
                    cap.t, sim.collect.get_base_pose(env.unwrapped).to_transformation_matrix()).tolist(),
            )
            audit["accepted"] = True
            actors = (cap.obs, target, shelf, slot, body, arrival, job)
            use_raw = False
            if (allow_raw and retract and setup == NOMINAL and not audit.get("retracted_arm_used")
                    and (not target_aware or audit["plan_source"] == "learned_endpoint")):
                use_raw = approach_check(env, actors[:-1], job, policy)["first_blocked_command"] is None
            audit["raw_nominal_path"] = use_raw
            plan = None if use_raw else (opening, learned, goal, entry, insertion)
            return actors, plan, cap.origin.copy()
    raise sim.Rejected("No verified pre-grasp configuration in the bounded setup bank")


def recapture_ids(audit, manifest, train):
    protocol = json.loads((audit / "protocol.json").read_text())
    rows = json.loads((audit / "summary.json").read_text())
    if (protocol["verified_manifest_sha256"] != digest(manifest) or len(rows) != 50
            or json.loads((audit / "finished.json").read_text())["cases"] != 50):
        raise ValueError("Recapture requires the completed audit of this source dataset")
    ids = {row["id"] for row in rows if row["split"] == "train" and row.get("matched_first_frame")
           and row["unscored_preparation_exceeds_guards"]}
    if len(ids) != 5 or not ids <= {row["job"]["id"] for row in train}:
        raise ValueError("Unexpected audit failure roster")
    return ids


def main(run, model, output, all_holdout=False, retract=False, target_aware=False, high_entry=False,
         recapture_audit=None):
    data = run / "verified_pilot50/verified_episodes"
    train, holdout = read_cohort(data)
    affected = recapture_ids(recapture_audit, data / "progress.json", train) if recapture_audit else set()
    donor, tucked = training_tuck(data, [r for r in train if r["job"]["id"] not in affected])
    scene_dir = Path(sim.SCENE_ROOT)
    scene = json.loads((scene_dir / "manifest.json").read_text())
    manifest = build_manifest(scene)
    nominal = {j["actor"]: j for j in manifest["jobs"] if not any(j["errors"])}
    chosen = ([r["job"] for r in train if r["job"]["id"] in affected] if recapture_audit else
              [row["job"] for row in holdout if row["job"]["row"] == 3 or all_holdout])
    output.mkdir()
    save_json(output / "protocol.json", dict(
        experiment=("guarded_train_only_recapture_v1" if recapture_audit else
                    "guarded_arrival_sim_geometry_v4" if high_entry else
                    "guarded_arrival_sim_geometry_v3" if target_aware
                    else "guarded_arrival_sim_geometry_v2" if retract else "guarded_arrival_sim_geometry_v1"),
        candidate_sha256=digest(model),
        uses_simulator_geometry=True, uses_holdout_actions_or_starts=False,
        base_drive="collection", setup_bank=SETUPS, tuck_training_episode=donor, tuck_frame=24,
        allow_retracted_start_ik=retract,
        require_learned_closure_near_target=target_aware, extra_geometry_yaw_radians=[-.18, .18, -.33, .33]
        if target_aware else [],
        high_insertion_branches=HIGH_BRANCHES if high_entry else [],
        high_insertion_min_clearance_m=HIGH_INSERTION_CLEARANCE_M if high_entry else None,
        recapture_audit=str(recapture_audit) if recapture_audit else None,
        source_dataset_modified=False,
        ids=[j["id"] for j in chosen], fixed_seed=20261115, hardware_deployment_ready=False))
    trace = install_trace()
    sim.initialize_sim()
    signal.signal(signal.SIGALRM, sim.planning_timeout)
    ref = sim.reconstruct_reference()
    policy = GuardedTrajectory(model)
    controls = dict(manifest["control"], control_hz=20)
    results = []
    with sim.extended_lift():
        env = sim.get_env(scene_dir / "scene")
        try:
            for source in chosen:
                trace.clear()
                job = nominal[source["actor"]]
                if recapture_audit:
                    job = dict(source, rollout_seed=job["rollout_seed"])
                audits, attempts = [], []
                if hasattr(sim.mplib, "set_global_seed"):
                    sim.mplib.set_global_seed(20261115)
                try:
                    actors, plan, origin = select_setup(env, ref, scene, job, policy, tucked, audits,
                                                       retract, target_aware, high_entry,
                                                       allow_raw=recapture_audit is None)
                    if plan is None:
                        policy.reset()
                        with reuse_prepared(actors, job):
                            result = rollout(sim, env, policy, job, ref, scene, controls, guard_origin=origin)
                    else:
                        result = rollout_repair(env, actors, policy, attempts, preplanned=plan, guard_origin=origin,
                                                record_output=output if recapture_audit else None)
                except sim.Rejected as e:
                    result = dict(steps=0, held_clear=False, reached_grasp=False, error=str(e))
                result.update(id=source["id"], sku=job["sku"], setup_attempts=audits,
                              executed_approach=any(a["accepted"] for a in audits))
                if recapture_audit:
                    result["job"] = source
                    if result.get("recording"):
                        result["recording"]["sha256"] = digest(output / result["recording"]["file"])
                    result["recapture_accepted"] = bool(result.get("recording") and result["held_clear"]
                                                       and not result["error"])
                save_json(output / f"{source['id']:03d}.json", dict(result=result, frames=trace))
                results.append(result)
                save_json(output / "summary.json", results)
                print("RESULT", json.dumps(result), flush=True)
        finally:
            env.close()
    save_json(output / "finished.json", dict(cases=len(results),
              train_replacements_verified=sum(r.get("recapture_accepted", False) for r in results)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--all-holdout", action="store_true")
    p.add_argument("--retract-start", action="store_true")
    p.add_argument("--target-aware", action="store_true")
    p.add_argument("--high-entry", action="store_true")
    p.add_argument("--recapture-audit", type=Path)
    a = p.parse_args()
    main(a.run, a.model, a.output, a.all_holdout, a.retract_start or a.target_aware or a.high_entry,
         a.target_aware or a.high_entry, a.high_entry, a.recapture_audit)
