"""Compare the replay-screened and 39-demo DiT on fixed held-out protocols."""

import argparse
import json
from pathlib import Path
import signal

import numpy as np

import collect_depth_grasp_pilot as sim
import evaluate_depth_grasp_sequence as sequence
from compare_depth_grasp_clean_dit import measured_errors
from depth_grasp_contract import save_json
from depth_grasp_trajectory_bc import fit_cohort
from diagnose_depth_grasp_matched import GuardedTrajectory, compare_commands, restore_collection_start
from evaluate_depth_grasp_dit import Policy, build_manifest, rollout, rollout_prepared
from train_depth_grasp_dit import preparation_exclusions, screen_full_replay, verified_recaptures
from train_depth_grasp_phase_bc import digest, read_cohort
from verify_depth_grasp_lane_evidence import verify_pass


def load(path):
    return json.loads(path.read_text())


def first_stock_state(result):
    if not result.get("rows") or "initial_observation_sha256" not in result["rows"][0]:
        return None
    return (result["initial_fixed_body"], result["initial_future_poses"],
            result["rows"][0]["initial_observation_sha256"])


def locked_cohorts(run, trial):
    data = run / "verified_pilot50/verified_episodes"
    ev = run / "evaluations"
    audit = ev / "depth_recorded_settle_audit_v01/comparison"
    previous = ev / "depth_recapture_replay_retrain_v02"
    recapture = previous / "replay/verified_replacements.json"
    train, val = read_cohort(data)
    excluded = preparation_exclusions(data, audit, train)
    replacements = verified_recaptures(data, audit, recapture, train, excluded)
    earlier = [replacements.get(r["job"]["id"], r) for r in train
               if r["job"]["id"] not in excluded or r["job"]["id"] in replacements]
    screened, decision = screen_full_replay(data, trial / "comparison", recapture, earlier, val)
    if not decision["retrain"] or load(trial / "screen.json") != json.loads(json.dumps(decision)):
        raise ValueError("No matching eligible replay-screened training decision")
    contract = dict(validation_episode_ids=[r["job"]["id"] for r in val], validation_episode_count=len(val),
                    excluded_preparation_failure_ids=sorted(excluded),
                    preparation_audit_sha256=digest(audit / "summary.json"), replay_report_sha256=digest(recapture),
                    recaptured_train_ids=sorted(replacements),
                    recaptured_train_sha256={str(i): r["sha256"] for i,r in replacements.items()})
    fits = {"previous_39": (earlier, previous), "replay_screened": (screened, trial)}
    return data, audit, train, val, fits, contract, decision


def fit_trajectories(run, trial, output):
    data, _, _, val, fits, _, decision = locked_cohorts(run, trial)
    output.mkdir()
    provenance=dict(parent_replay_screen_sha256=digest(trial/"screen.json"),
                    parent_audit_sha256=decision["full_audit_sha256"],
                    whole_trajectory_once_per_pick=True)
    for label,(records,_) in fits.items():
        fit_cohort(data,output/label,records,val,provenance)
    save_json(output/"finished.json",dict(fits=sorted(fits),**provenance))


def main(run, trial, output, trajectory_fits=None):
    data, audit, train, val, fits, contract, decision = locked_cohorts(run, trial)
    excluded = set(contract["excluded_preparation_failure_ids"])
    policies, hashes = {}, {}
    for label, (records, folder) in fits.items():
        if trajectory_fits is not None:
            fitted=trajectory_fits/label
            checkpoint=fitted/"model.npz"
            evidence=load(fitted/"validation.json")
            expected=dict(parent_replay_screen_sha256=digest(trial/"screen.json"),
                          train_episode_ids=[r["job"]["id"] for r in records],
                          validation_episode_ids=contract["validation_episode_ids"],
                          model_sha256=digest(checkpoint))
            if any(evidence.get(k)!=v for k,v in expected.items()):
                raise ValueError("Whole-trajectory checkpoint did not match the recorded fit")
            hashes[label]=expected["model_sha256"]
            policies[label]=GuardedTrajectory(checkpoint)
            continue
        if [x["epoch"] for x in load(folder / "model/metrics.json")] != list(range(1, 17)):
            raise ValueError("Require two completed 16-epoch fits")
        expected = dict(contract, training_episode_ids=[r["job"]["id"] for r in records],
                        train_episode_count=len(records))
        if folder == trial:
            expected.update(full_replay_audit_sha256=decision["full_audit_sha256"],
                            excluded_full_replay_ids=sorted(decision["confirmed_exclusions"]))
        checkpoint = folder / "model/latest.pt"
        expected["epoch"] = 16
        hashes[label] = digest(checkpoint)
        policies[label] = Policy(checkpoint, "cuda", bounded_ddim=True, audited_contract=expected)

    safe_ids = {r["id"] for r in load(audit / "summary.json") if r["split"] == "validation"
                and r.get("matched_first_frame") and not r["unscored_preparation_exceeds_guards"]}
    if len(safe_ids) != 7 or not safe_ids <= {r["job"]["id"] for r in val}:
        raise ValueError("Archived comparison changed its seven guard-eligible starts")
    scene_dir = Path(sim.SCENE_ROOT)
    scene = load(scene_dir / "manifest.json")
    manifest = build_manifest(scene)
    controls = dict(manifest["control"], control_hz=20)
    nominal = [j for j in manifest["jobs"] if not any(j["errors"])]
    jobs = {j["actor"]: j for j in nominal}
    keys = sorted({(r["job"]["level"], r["job"]["column"]) for r in val})
    lanes = [[j for j in nominal if (j["level"],j["column"]) == key] for key in keys]
    if len(lanes) != 9 or any([j["row"] for j in lane] != [1,2,3] for lane in lanes):
        raise ValueError("Continuous comparison must cover all nine original validation columns")
    rows = {r["job"]["id"]: r for r in train + val}
    _, tucked = sequence.training_tuck(data, [r for r in train if r["job"]["id"] not in excluded])
    tolerances = dict(maximum_future_translation_m=sequence.MAX_FUTURE_SHIFT_M,
                      maximum_future_rotation_deg=sequence.MAX_FUTURE_ROTATION_DEG,
                      maximum_base_rotation_deg=sequence.MAX_BASE_ROTATION_DEG)
    output.mkdir()
    protocol=("rescreened_dit_archived_and_uninterrupted_v1" if trajectory_fits is None else
              "rescreened_whole_trajectory_archived_and_uninterrupted_v1")
    save_json(output / "protocol.json", dict(protocol=protocol,
        checkpoint_sha256=hashes, archived_ids=sorted(safe_ids), lanes=lanes, controls=controls,
        no_motion_planning_for_policy_actions=True, simulator_target_mask=True, not_placement=True,
        initial_station_setup_uses_geometry=True, same_seed_for_both_fits=True,
        learned_plan_uses_one_start_observation=trajectory_fits is not None,
        placement_simulated_by_retiring_only_verified_held_clear_actor=True, **tolerances))
    trace = sequence.install_trace()
    sim.initialize_sim()
    signal.signal(signal.SIGALRM, sim.planning_timeout)
    ref = sim.reconstruct_reference()
    archived, continuous = [], []
    with sim.extended_lift():
        env = sim.get_env(scene_dir / "scene")
        try:
            for ident in sorted(safe_ids):
                row = rows[ident]
                job = dict(row["job"], rollout_seed=jobs[row["job"]["actor"]]["rollout_seed"])
                with np.load(data / row["file"], allow_pickle=False) as f:
                    ep = {k: f[k] for k in ("action", "phase", "state", "slot_in_arm", "head_mask", "head_depth_raw_mm")}
                for label, policy in policies.items():
                    if trajectory_fits is not None:
                        policy.reset()
                    checks = []
                    trace.clear()
                    with restore_collection_start(env, sim, ref, row, data, rows, ep, checks, base_hold=False):
                        one = rollout(sim, env, policy, job, ref, scene, controls)
                    one.update(compare_commands(trace, ep), **measured_errors(trace, ep),
                               label=label, id=ident, initial_check=checks[-1])
                    save_json(output / f"archived_{ident:03d}_{label}.json", dict(result=one, frames=trace))
                    archived.append(one)
                    save_json(output / "archived_summary.json", archived)
            for lane in lanes:
                pair = {}
                for label, policy in policies.items():
                    folder = output / label
                    folder.mkdir(exist_ok=True)
                    lane_path = folder / f"level_{lane[0]['level']}_column_{lane[0]['column']:02d}.json"
                    sim.mplib.set_global_seed(20261115)

                    def pick(live_env, actors, origin):
                        if trajectory_fits is not None:
                            policy.reset()
                        return rollout_prepared(sim, live_env, policy, actors, controls,
                                                guard_origin=origin, record_start=True)

                    one = sequence.run_lane(env, lane, ref, scene, None, tucked, lane_path, trace,
                                            None, False, 0., True, True, live_pick=pick)
                    verified = False
                    if one["completed_without_prior_row_disturbance"]:
                        try:
                            one["independent_motion_checks"] = verify_pass(folder, lane, one, tolerances)
                            verified = True
                        except ValueError as exc:
                            one["independent_rejection"] = str(exc)
                    save_json(lane_path, one)
                    pair[label] = dict(result_path=str(lane_path.relative_to(output)), all_three_verified=verified,
                                       verified_pick_count=sum(r["held_clear"] for r in one["rows"]),
                                       initial=first_stock_state(one))
                before, after = (p["initial"] for p in pair.values())
                continuous.append(dict(level=lane[0]["level"], column=lane[0]["column"], sku=lane[0]["sku"],
                                       matched_first_observation=before is not None and before == after, fits=pair))
                save_json(output / "continuous_summary.json", continuous)
        finally:
            env.close()
    save_json(output / "finished.json", dict(archived=len(archived), continuous_column_pairs=len(continuous),
        matched_column_pairs=sum(x["matched_first_observation"] for x in continuous), no_promotion=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "trial", "output"):
        p.add_argument(f"--{arg}", required=True, type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--fit-trajectories",action="store_true")
    group.add_argument("--trajectory-fits",type=Path)
    args=vars(p.parse_args())
    if args.pop("fit_trajectories"):
        args.pop("trajectory_fits")
        fit_trajectories(**args)
    else:
        main(**args)
