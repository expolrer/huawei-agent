"""Collect and independently replay fixed-station training lanes; do not train."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import signal

import numpy as np

import collect_depth_grasp_pilot as sim
import evaluate_depth_grasp_sequence as sequence
from assemble_depth_grasp_cohort import validate_episode
from depth_grasp_contract import save_json
from evaluate_depth_grasp_dit import build_manifest
from train_depth_grasp_phase_bc import digest, read_cohort
from verify_depth_grasp_lane_evidence import select_capture_lanes, summarize


def read_json(path):
    return json.loads(path.read_text())


def replay(env, lane, ref, scene, tucked, result, directory, *, on_opening_replayed=None, early_close=None,
           replay_audit=None, recovery_prefix=None, on_handoff_replayed=None, first_retirement_context=None,
           on_verified_timing_variant=None, retirement_timing_probe=False):
    if retirement_timing_probe:
        from probe_depth_grasp_retirement_timing import require_probe
        require_probe(lane,result,first_retirement_context,early_close,replay_audit,
                      (on_opening_replayed,on_handoff_replayed,on_verified_timing_variant,recovery_prefix))
    if early_close is not None and (on_opening_replayed is not None or replay_audit is None):
        raise ValueError("A counterfactual replay cannot be used to export training observations")
    if recovery_prefix is not None and (early_close is not None or replay_audit is None):
        raise ValueError("Corrective replay needs a separate audited protocol")
    if on_verified_timing_variant is not None and (early_close is None or early_close["row"] not in (2,3)
            or on_handoff_replayed is not None or first_retirement_context is not None):
        raise ValueError("Timing variant export requires a separate verified later-row intervention")
    if on_handoff_replayed is not None and not (recovery_prefix and recovery_prefix.get("brake_handoff")):
        raise ValueError("Only a strict brake-and-settle replay can export handoff observations")
    if first_retirement_context is not None and (recovery_prefix is not None or (early_close is not None and not retirement_timing_probe)
            or replay_audit is None or not result["rows"][0].get("context_only") or len(lane)!=3):
        raise ValueError("Post-retirement expert suffix needs an independent untouched replay")
    actors, origin, _ = sequence.prepare_collection_sequence(env, lane[0], ref, scene, tucked, True)
    actors = sequence.await_stable_stock(env, lane, actors, origin, {})
    _, _, shelf, _, body, arrival, _ = actors
    future = sequence.FutureRows(env.unwrapped.actors["products"], lane)
    poses = result["initial_future_poses"]
    if set(poses) != set(future.reference):
        raise ValueError("Incomplete captured initial poses")
    for name, pose in poses.items():
        shift, turn = sequence.pose_delta(tuple(map(np.asarray, pose)), future.reference[name])
        if shift > 1e-5 or turn > .01:
            raise ValueError(f"Different initial stock pose: {name}")

    class ReplayCapture(sim.Capture):
        def monitor(self):
            super().monitor()
            future.check()

        def tick(self, q, g):
            super().tick(q, g)
            current = sim.collect.get_base_pose(self.unwrapped)
            _, rotation = sequence.pose_delta((origin[-7:-4], origin[-4:]),
                                              (np.asarray(current.p), np.asarray(current.q)))
            if rotation > sequence.MAX_BASE_ROTATION_DEG:
                raise sim.Rejected("Base rotated during independent replay")
            future.check()

    def forbid_reset(*args, **kwargs):
        raise RuntimeError("Reset between independently replayed picks")

    def capture(obs, target, slot, job):
        cap = ReplayCapture(env, obs, target, shelf, slot, retain_frames=False, body_target=body)
        cap.origin = origin.copy()
        cap.strict_preparation = True
        cap.register_rear(job)
        return cap

    original_reset = env.reset
    checked = []
    changed = False
    handoff_output = None
    timing_outputs = []
    from depth_grasp_successor_reobserve import head_pixels, successor_home
    reobserve_home = successor_home(recovery_prefix, lane)
    env.reset = forbid_reset
    try:
        for i, (job, row) in enumerate(zip(lane, result["rows"], strict=True)):
            future.watch_after(lane, i)
            if i:
                actors = sequence.live_actors(env, job, shelf, body, arrival)
            obs, target, _, slot, _, _, _ = actors
            evidence = read_json(directory / row["trace"])
            transition = evidence.get("between_pick_transition", [])
            if i == 1 and reobserve_home is not None:
                from depth_grasp_rehome import HOME_ARM_TOL_RAD, HOME_FINGER_TOL_M, arrival_home
                reported = row["successor_reobservation"]
                if (not transition or reported["arrival_return"]["ticks"] != len(transition)
                        or not reported["head_target_pixels"]
                        or any(not s["completed_guard_step"] or s["phase"] != 0 or s["contacts"]
                               or s["event"]["held"] or s["event"]["target_neighbor_contact"] for s in transition)):
                    raise ValueError("Second-row re-observation was not physically verified")
                future.watch_after(lane, i-1)
                with capture(obs, target, slot, job) as cap:
                    for step in transition:
                        cap.tick(step["command_arm"], step["command_gripper"])
                        if cap.trace[-1] != step:
                            raise ValueError("Second-row re-observation did not independently replay exactly")
                    state = arrival_home(env)
                    pixels = head_pixels(cap)
                    if (np.max(np.abs(state[:7]-reobserve_home[:7])) > HOME_ARM_TOL_RAD
                            or abs(state[7]-reobserve_home[7]) > HOME_FINGER_TOL_M
                            or pixels != reported["head_target_pixels"]):
                        raise ValueError("Independent re-observation did not reproduce the visible start")
                    obs = cap.obs
                    replay_audit["verified_successor_reobservation"] = dict(
                        ticks=len(transition), head_target_pixels=pixels,
                        stock_peaks_m_deg={name: value.copy() for name, value in future.peaks.items()})
                future.watch_after(lane, i)
            elif recovery_prefix is not None and transition:
                raise ValueError("Unexpected between-pick intervention in the recovery replay")
            if first_retirement_context is not None and i==0:
                from depth_grasp_next_row_context import replay_first_context
                if (row.get("recording") or evidence["preparation"] or evidence["between_pick_transition"]
                        or evidence["steps"]!=first_retirement_context["expected_frames"]):
                    raise ValueError("The first retirement is unchanged context, not a label")
                with capture(obs,target,slot,job) as cap:
                    first=sequence.pick_start_fingerprint(env,actors,future,lane)
                    replay_first_context(cap,first_retirement_context,first)
                target.set_pose(sim.sapien.Pose(p=[18.+job["row"],18.,1.],q=target.pose.sp.q))
                future.check()
                replay_audit["independent_first_pick_context"]=dict(
                    trace_sha256=first_retirement_context["first_trace_sha256"],steps=len(cap.events),trainable=False)
                checked.append(dict(actor=job["actor"],row=job["row"],context_only=True))
                if retirement_timing_probe:
                    checked[-1]["next_stock_max_m_deg"]=future.peaks
                    replay_audit.setdefault("held_clear_rows",[]).append(dict(row=job["row"],
                        minimum_final_clearance_m=min(x["clearance_m"] for x in cap.events[-6:]),
                        max_base_drift_m=cap.max_base_drift,max_lift_drift_m=cap.max_lift_drift))
                continue
            if first_retirement_context is not None and i==1:
                from depth_grasp_next_row_context import check_second_entry
                live=sequence.pick_start_fingerprint(env,actors,future,lane[1:])
                check_second_entry(first_retirement_context,live,job["actor"])
                replay_audit["independent_second_entry"]=live
            prep = evidence["preparation"]
            recovering = recovery_prefix is not None and i == 0
            expected_preparation=15 if i==2 else 0
            handoff=None
            if recovering:
                from depth_grasp_recovery_prefix import prefix_steps, replay_prefix
                n=prefix_steps(recovery_prefix)
                expected_preparation=n
                if prep[:n] != recovery_prefix["expected_frames"]:
                    raise ValueError("Captured approach does not match its recovery witness")
                if recovery_prefix.get("brake_handoff"):
                    from depth_grasp_recovery_handoff import settle_handoff
                    handoff=row["recovery_handoff"]
                    expected_preparation+=handoff["brake_ticks"]+handoff["settle_ticks"]
            if len(prep) != expected_preparation:
                raise ValueError("Missing or unexpected between-row preparation")
            opening = []
            braking = []
            recapture = on_verified_timing_variant is not None and job["row"]>=early_close["row"]
            live_frames = []
            if prep:
                with capture(obs, target, slot, job) as cap:
                    if recovering:
                        initial=sequence.pick_start_fingerprint(env,actors,future,lane)
                        replay_prefix(cap,recovery_prefix,initial)
                        replay_audit["verified_recovery_transition_steps"]=len(cap.events)
                        if handoff is not None:
                            again=settle_handoff(cap,recovery_prefix,
                                                observe=braking.append if on_handoff_replayed is not None else None)
                            if again!=handoff or cap.trace!=prep:
                                raise ValueError("Physical brake/settle handoff did not replay exactly")
                            replay_audit["verified_recovery_handoff"]=again
                    for step in (() if recovering else prep):
                        if on_opening_replayed is not None or recapture:
                            if (step["phase"] != 0 or not step["completed_guard_step"] or
                                    step["event"]["held"]):
                                raise ValueError("Opening prefix includes an unverified or carrying step")
                            command = np.r_[step["command_arm"], step["command_gripper"], body, 0., 0.]
                            opening.append(cap.read(command.astype(np.float32)))
                        cap.tick(step["command_arm"], step["command_gripper"])
                    obs = cap.obs
            record = row["recording"]
            path = directory / "episodes" / record["file"]
            if digest(path) != record["sha256"]:
                raise ValueError(f"Recording digest changed: {path}")
            validate_episode(record, path)
            if (recovering and record["frames"]+expected_preparation>600
                    or reobserve_home is not None and i==1 and record["frames"]+len(transition)>600):
                raise ValueError("Recovery plus supervision exceeds the original per-pick budget")
            with np.load(path, allow_pickle=False) as f, capture(obs, target, slot, job) as cap:
                frames = {k: f[k] for k in f.files}
                window = None
                if early_close is not None and job["actor"] == early_close["actor"]:
                    from depth_grasp_early_close import intervention_window
                    if (digest(directory / row["trace"]) != early_close["source_trace_sha256"]
                            or record["sha256"] != early_close["source_episode_sha256"] or job["row"] != early_close["row"]):
                        raise ValueError("Early-closure trial does not match source trajectory and actor")
                    window = intervention_window(early_close,frames["phase"],frames["action"])
                    replay_audit["expected_mutation_frames"] = len(window[2])
                for step, action in enumerate(frames["action"]):
                    # Rows 1 and 2 record their 12 strict opening steps inside the episode.
                    cap.strict_preparation = i < 2 and step < 12
                    cap.phase = int(frames["phase"][step])
                    if replay_audit is not None:
                        replay_audit.update(active_row=job["row"], active_frame=step, active_phase=cap.phase)
                    if not changed:
                        observed = cap.read(np.r_[action, body, 0., 0.])
                        for key, actual in observed.items():
                            expected = frames[key][step]
                            equal = (np.allclose(expected, actual, rtol=0, atol=1e-5)
                                     if expected.dtype.kind == "f" else np.array_equal(expected, actual))
                            if not equal:
                                raise ValueError(f"Replay mismatch for {job['actor']} at frame {step}: {key}")
                    mutated=window is not None and window[0] <= step < window[1]
                    g=action[7]
                    if mutated:
                        changed = True
                        cap.phase = 1
                        replay_audit["verified_prefix_before_mutation"] = window[0]
                        replay_audit["passed_mutation_frames"] = step-window[0]
                        g=window[2][step-window[0]]
                    if recapture:
                        live_frames.append(cap.read(np.r_[action[:7],g,body,0.,0.].astype(np.float32)))
                    cap.tick(action[:7],g)
                    if mutated:
                        replay_audit["passed_mutation_frames"] += 1
                    if cap.phase >= 2 and not cap.events[-1]["held"]:
                        raise sim.Rejected("Replay lost grasp before fully clearing the shelf")
                sim.verify_held_exit(cap)
                if replay_audit is not None:
                    replay_audit.setdefault("held_clear_rows",[]).append(dict(row=job["row"],
                        minimum_final_clearance_m=min(x["clearance_m"] for x in cap.events[-6:]),
                        max_base_drift_m=cap.max_base_drift,max_lift_drift_m=cap.max_lift_drift))
                if opening and on_opening_replayed is not None:
                    on_opening_replayed(job, record, frames, opening)
                if recapture:
                    measured=dict(record,exit_clearance_m=min(x["clearance_m"] for x in cap.events[-6:]),
                                  max_base_drift_m=cap.max_base_drift,max_lift_drift_m=cap.max_lift_drift)
                    timing_outputs.append((job,measured,frames,live_frames,opening))
                if braking:
                    handoff_output=(job,record,frames,braking,prep[n:],handoff)
            if i < 2:
                target.set_pose(sim.sapien.Pose(p=[18. + job["row"], 18., 1.], q=target.pose.sp.q))
                future.check()
            checked.append(dict(actor=job["actor"], row=job["row"], sha256=record["sha256"],
                                frames=record["frames"], next_stock_max_m_deg=future.peaks))
    finally:
        env.reset = original_reset
    if early_close is not None and (not changed or len(checked) != 3):
        raise ValueError("The requested counterfactual was not fully applied and verified")
    if on_handoff_replayed is not None:
        if handoff_output is None or len(checked)!=3:
            raise ValueError("Handoff observations cannot be exported without a full verified lane")
        on_handoff_replayed(*handoff_output)
    if on_verified_timing_variant is not None:
        if [x[0]["row"] for x in timing_outputs]!=list(range(early_close["row"],4)):
            raise ValueError("Timing variant did not reobserve every affected stock row")
        for item in timing_outputs:
            on_verified_timing_variant(*item)
    return checked


def main(run, baseline, output):
    data = run / "verified_pilot50/verified_episodes"
    train, val = read_cohort(data)
    protocol = read_json(baseline / "protocol.json")
    coverage = summarize(baseline)
    if not coverage["terminal"] or coverage["observed_columns"] != 36:
        raise ValueError("The baseline must finish all 36 columns")
    if (protocol["protocol"] != "sim_no_reset_common_station_collection_v1" or
            protocol["standard_approach_retime_budget"] != 430 or
            protocol["minimum_closing_clearance_for_later_rows_m"] != .003 or
            protocol["collection_and_exit_joint_speed_scale"] != 1. or
            protocol["pre_pick_stock_settle"] is None):
        raise ValueError("Unexpected fixed-station baseline protocol")
    lanes, excluded = select_capture_lanes(protocol, coverage, val)
    tuck_id, tucked = sequence.training_tuck(data, [r for r in train if r["job"]["id"] not in {7,11,15,31,33}])
    if tuck_id != protocol["tuck_training_id"]:
        raise ValueError("Different retracted pose reference from the baseline")
    scene_dir = Path(sim.SCENE_ROOT)
    scene = read_json(scene_dir / "manifest.json")
    jobs = {j["actor"]: j for j in build_manifest(scene)["jobs"] if not any(j["errors"])}
    if any(jobs.get(j["actor"]) != j for lane in lanes for j in lane):
        raise ValueError("Baseline scene instances changed")
    output.mkdir()
    save_json(output / "protocol.json", dict(
        protocol="uninterrupted_depth_training_capture_v1", lanes=lanes, excluded_validation_columns=excluded,
        baseline_sha256=digest(baseline / "summary.json"), split_sha256=digest(data / "progress.json"),
        scene_sha256=digest(scene_dir / "manifest.json"), tuck_id=tuck_id, seed=20261115,
        original_collision_assets=True, uses_simulator_geometry=True, not_placement=True,
        not_a_deployment_evaluation=True, no_training=True))
    capture_lanes(output, lanes, scene_dir, scene, tucked)


def capture_lanes(output, lanes, scene_dir, scene, tucked, ref=None, *, lift_already_extended=False):
    results = []
    if lanes:
        if ref is None:
            sim.initialize_sim()
            ref = sim.reconstruct_reference()
        signal.signal(signal.SIGALRM, sim.planning_timeout)
        base_capture = sim.Capture
        lift_context=nullcontext() if lift_already_extended else sim.extended_lift()
        with lift_context:
            for lane in lanes:
                if shutil.disk_usage(output).free < 12 * 1024**3:
                    raise OSError("Disk reserve is below 12 GiB")
                first = lane[0]
                trial = output / f"level_{first['level']}_column_{first['column']:02d}"
                (trial / "episodes").mkdir(parents=True)
                row = dict(level=first["level"], column=first["column"], sku=first["sku"], passed=False)
                stage="capture"
                try:
                    trace = sequence.install_trace()
                    sim.mplib.set_global_seed(20261115)
                    env = sim.get_env(scene_dir / "scene")
                    try:
                        result = sequence.run_lane(env, lane, ref, scene, None, tucked, trial / "lane.json",
                                                   trace, 430, True, .003, True, True,
                                                   record_episodes=trial / "episodes")
                    finally:
                        sim.Capture = base_capture
                        env.close()
                    if not result["completed_without_prior_row_disturbance"]:
                        raise sim.Rejected("Capture did not pass all three rows; see lane.json")
                    sim.mplib.set_global_seed(20261115)
                    env = sim.get_env(scene_dir / "scene")
                    try:
                        stage="replay"
                        row["verified_rows"] = replay(env, lane, ref, scene, tucked, result, trial)
                    finally:
                        env.close()
                    row["passed"] = True
                except sim.Rejected as e:
                    row.update(rejection=str(e),rejected_at=stage)
                except ValueError as e:
                    if stage!="replay":
                        raise
                    row.update(rejection=str(e),rejected_at=stage)
                results.append(row)
                save_json(output / "summary.json", results)
    save_json(output / "finished.json", dict(attempted=len(results), verified=sum(r["passed"] for r in results),
                                             finished=True, no_training=True))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for argument in ("run", "baseline", "output"):
        p.add_argument(f"--{argument}", required=True, type=Path)
    main(**vars(p.parse_args()))
