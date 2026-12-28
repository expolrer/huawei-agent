"""Compare DiTs on the same archived observations and physics starts."""

import argparse
import json
from pathlib import Path
import signal

import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import save_json
from diagnose_depth_grasp_drift import install_trace
from diagnose_depth_grasp_matched import RestoreMismatch, compare_commands, restore_collection_start
from evaluate_depth_grasp_dit import Policy, build_manifest, rollout
from train_depth_grasp_dit import preparation_exclusions, verified_recaptures
from train_depth_grasp_phase_bc import digest, read_cohort


def guarded_withdrawal(cap, controls):
    planner = sim.FrameConsistentPlanner(cap.env, debug=False, vis=False, print_env_info=False,
                                         verbose=False, joint_vel_limits=.9, joint_acc_limits=2.5)
    planner.sync_world()
    pp = planner.planner
    name = sim.collect.get_fcl_object_name(cap.actor)
    world = pp.planning_world
    world.attach_object(name, pp.robot.get_name(), pp.move_group_link_id,
                        ["gripper_link", "l_gripper_finger_link", "r_gripper_finger_link"])
    if not world.is_object_attached(name):
        raise sim.Rejected("Handoff has no collision model for the held target")
    planner.tracked_actor, planner.tracked_object_name = cap.actor, name

    def tick(command):
        if len(cap.events) >= controls["max_steps"]:
            raise sim.Rejected("Withdraw step budget exhausted")
        cap.tick(command, -1.)

    tcp = sim.collect.get_tcp_pose(cap.unwrapped)
    distance = max(.10, .035-cap.events[-1]["clearance_m"])
    for waypoint in (tcp.p-.035*cap.inward+[0., 0., .005],
                     tcp.p-distance*cap.inward+[0., 0., .016]):
        signal.alarm(45)
        try:
            path = sim.path_for(cap, planner, sim.sapien.Pose(p=waypoint, q=tcp.q), escape=True)
        finally:
            signal.alarm(0)
        for cmd in path:
            tick(cmd)
        for _ in range(10):
            tick(path[-1])
        if np.linalg.norm(sim.collect.get_tcp_pose(cap.unwrapped).p-waypoint) > .02:
            raise sim.Rejected("Physical TCP missed the withdrawal waypoint")
    for _ in range(controls["require_consecutive_holds"]):
        tick(path[-1])
    if not all(e["held"] and e["clearance_m"] >= controls["clearance_m"] and not e["target_neighbor_contact"]
               for e in cap.events[-controls["require_consecutive_holds"]:]):
        raise sim.Rejected("No verified held clearance after handoff")


def measured_errors(trace, ep):
    n = min(60, len(trace), len(ep["state"])-1)
    if not n or any("measured_arm" not in f for f in trace[:n]):
        return {}
    actual = np.asarray([f["measured_arm"] for f in trace[:n]])
    commands = np.asarray([f["command_arm"] for f in trace[:n]])
    return dict(first60_post_step_state_mae_rad=float(np.abs(actual-ep["state"][1:n+1,:7]).mean()),
                first60_command_tracking_mae_rad=float(np.abs(actual-commands).mean()))


def main(run, audit, original, cleaned, output, handoff_case=None, recapture_report=None):
    data = run / "verified_pilot50/verified_episodes"
    train, holdout = read_cohort(data)
    excluded = preparation_exclusions(data, audit, train)
    rows = {r["job"]["id"]: r for r in train + holdout}
    audited_rows = json.loads((audit / "summary.json").read_text())
    strict = {r["id"]: not r["unscored_preparation_exceeds_guards"] for r in audited_rows
              if r["split"] == "validation" and r.get("matched_first_frame")}
    if set(strict) != {r["job"]["id"] for r in holdout} or sum(strict.values()) != 7:
        raise ValueError("Validation starts were not completely audited")
    train_ids = [r["job"]["id"] for r in train if r["job"]["id"] not in excluded]
    contract = dict(training_episode_ids=train_ids, train_episode_count=len(train_ids),
                    validation_episode_ids=[r["job"]["id"] for r in holdout],
                    validation_episode_count=len(holdout), excluded_preparation_failure_ids=sorted(excluded),
                    preparation_audit_sha256=digest(audit / "summary.json"))
    replayed = None
    if recapture_report:
        if handoff_case is not None:
            raise ValueError("A recapture comparison runs the full predefined cohort")
        replayed = verified_recaptures(data, audit, recapture_report, train, excluded)
        ids = [r["job"]["id"] for r in train if r["job"]["id"] not in excluded or r["job"]["id"] in replayed]
        replacement_contract = dict(contract, training_episode_ids=ids, train_episode_count=len(ids),
                                    replay_report_sha256=digest(recapture_report), recaptured_train_ids=sorted(replayed),
                                    recaptured_train_sha256={str(i): rec["sha256"] for i,rec in replayed.items()})
        before = Policy(original, "cuda", bounded_ddim=True, audited_contract=contract)
        after = Policy(cleaned, "cuda", bounded_ddim=True, audited_contract=replacement_contract)
        protocol = "verified_recapture_dit_comparison_v1"
        policies = {"clean_baseline":before, "recapture_fit":after, "recapture_fit_then_guarded_withdraw":after}
    elif handoff_case is None:
        protocol = "audited_dit_paired_archived_start_v1"
        policies = {"original": Policy(original, "cuda", bounded_ddim=True),
                    "audited": Policy(cleaned,"cuda",bounded_ddim=True,audited_contract=contract)}
    else:
        if not strict.get(handoff_case):
            raise ValueError("Handoff diagnostics require a preparation-safe held-out case")
        holdout = [r for r in holdout if r["job"]["id"] == handoff_case]
        protocol = "audited_dit_guarded_withdraw_handoff_v1"
        cleaned_policy = Policy(cleaned, "cuda", bounded_ddim=True, audited_contract=contract)
        policies = {"audited": cleaned_policy, "audited_then_guarded_withdraw": cleaned_policy}
    scene_dir = Path(sim.SCENE_ROOT)
    scene = json.loads((scene_dir / "manifest.json").read_text())
    manifest = build_manifest(scene)
    controls = dict(manifest["control"], control_hz=20)
    nominal = {j["actor"]: j for j in manifest["jobs"] if not any(j["errors"])}
    output.mkdir()
    save_json(output / "protocol.json", dict(
        protocol=protocol, audit_sha256=contract["preparation_audit_sha256"],
        checkpoints_sha256={"baseline": digest(original), "candidate": digest(cleaned)}, controls=controls,
        preparation_safe_holdout={str(k): v for k,v in strict.items()}, sampler="bounded_ddim",
        recaptured_train_ids=sorted(replayed) if replayed else None,
        replay_report_sha256=digest(recapture_report) if recapture_report else None,
        handoff_case=handoff_case,
        handoff_uses_simulator_grasp_event_and_geometry=handoff_case is not None or recapture_report is not None,
        same_collection_drive=True, archived_start_not_independent_consecutive_pick=True))
    trace = install_trace()
    sim.initialize_sim()
    signal.signal(signal.SIGALRM, sim.planning_timeout)
    ref = sim.reconstruct_reference()
    results = []
    with sim.extended_lift():
        env = sim.get_env(scene_dir / "scene")
        try:
            for row in holdout:
                job = dict(row["job"], rollout_seed=nominal[row["job"]["actor"]]["rollout_seed"])
                ident = job["id"]
                with np.load(data / row["file"], allow_pickle=False) as recording:
                    ep = {k: recording[k] for k in ("action", "phase", "state", "slot_in_arm",
                                                   "head_mask", "head_depth_raw_mm")}
                for label, policy in policies.items():
                    assisted = label.endswith("withdraw")
                    if assisted and not strict[ident]:
                        continue
                    checks = []
                    trace.clear()
                    with restore_collection_start(env, sim, ref, row, data, rows, ep, checks, base_hold=False):
                        try:
                            result = rollout(sim, env, policy, job, ref, scene, controls,
                                             after_stable_grasp=guarded_withdrawal if assisted else None)
                        except RestoreMismatch as e:
                            save_json(output / f"{ident:03d}_{label}_restore_error.json", dict(error=str(e), checks=checks))
                            raise
                    result.update(compare_commands(trace,ep), **measured_errors(trace,ep), id=ident, sku=job["sku"],
                                  label=label, preparation_safe=strict[ident], initial_check=checks[-1],
                                  assisted_withdrawal=assisted)
                    save_json(output / f"{ident:03d}_{label}.json", dict(result=result, frames=trace))
                    results.append(result)
                    save_json(output / "summary.json", results)
                    print("RESULT", json.dumps(result), flush=True)
        finally:
            env.close()
    save_json(output / "finished.json", dict(results=len(results)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "audit", "original", "cleaned", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--handoff-case", type=int)
    p.add_argument("--recapture-report", type=Path)
    main(**vars(p.parse_args()))
