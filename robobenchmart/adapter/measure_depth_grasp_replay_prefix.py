"""Recover measured joint states from saved guarded commands, without re-running inference."""

import argparse
import json
from pathlib import Path

import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import save_json
from diagnose_depth_grasp_matched import restore_collection_start
from evaluate_depth_grasp_dit import build_manifest
from train_depth_grasp_phase_bc import digest, read_cohort
from verify_depth_grasp_lane_evidence import rotation_deg


def load(path):
    return json.loads(path.read_text())


def replay(env, job, ref, scene, archived, expert, limit):
    obs, actor, shelf, slot, body, _ = sim.prepare_exposed_slot(env, job, ref, scene)
    measurements = []
    peaks = np.zeros(3)
    with sim.Capture(env, obs, actor, shelf, slot, retain_frames=False, body_target=body) as cap:
        cap.register_rear(job)
        for index, original in enumerate(archived[:limit], 1):
            if original["step"] != index or not original["completed_guard_step"]:
                raise ValueError("Expected consecutive, guard-accepted source commands")
            cap.phase = original["phase"]
            cap.tick(original["command_arm"], original["command_gripper"])
            actual_body = sim.collect.fixed_body_state(cap.unwrapped)
            actual_target = actor.pose.sp.p
            errors = (np.max(np.abs(actual_body[-7:-4]-original["base_xyz"])),
                      rotation_deg(actual_body[-4:], original["base_quat"]),
                      np.max(np.abs(np.asarray(actual_target)-original["target_xyz"])))
            event = cap.events[-1]
            if (errors[0]>2e-5 or errors[1]>.02 or errors[2]>2e-5
                    or abs(actual_body[2]-original["lift_m"])>2e-5
                    or event["held"]!=original["event"]["held"]
                    or event["target_neighbor_contact"]!=original["event"]["target_neighbor_contact"]
                    or abs(event["clearance_m"]-original["event"]["clearance_m"])>2e-5):
                raise ValueError(f"Saved physical command prefix does not reproduce at step {index}: {errors}")
            peaks = np.maximum(peaks, errors)
            measurements.append(sim.collect.arm_state(cap.unwrapped,cap.joint_names)[:7].tolist())
    actual=np.asarray(measurements)
    command=np.asarray([f["command_arm"] for f in archived[:limit]])
    return dict(steps=limit, covered_full_60_steps=limit==60, measured_arm=measurements,
                max_reproduction_error_base_m_deg_target_m=peaks.tolist(),
                measured_expert_mae_rad=float(np.abs(actual-expert["state"][1:limit+1,:7]).mean()),
                measured_command_mae_rad=float(np.abs(actual-command).mean()))


def main(run, comparison, output):
    data = run / "verified_pilot50/verified_episodes"
    train, val = read_cohort(data)
    protocol=load(comparison/"protocol.json")
    if protocol["protocol"]!="rescreened_dit_archived_and_uninterrupted_v1":
        raise ValueError("Unexpected archived evaluation protocol")
    jobs={(r["job"]["id"]):r["job"] for r in val}
    pairs=[(i,label) for i in protocol["archived_ids"] for label in ("previous_39","replay_screened")]
    if len(pairs)!=14 or len({i for i,_ in pairs})!=7 or not set(i for i,_ in pairs)<=jobs.keys():
        raise ValueError("Expected fourteen trials from seven original evaluation starts")
    summary=load(comparison/"archived_summary.json")
    if [(x["id"],x["label"]) for x in summary]!=pairs:
        raise ValueError("Incomplete or changed source order")
    rows={r["job"]["id"]:r for r in train+val}
    scene_dir=Path(sim.SCENE_ROOT)
    scene=load(scene_dir/"manifest.json")
    nominal={j["actor"]:j for j in build_manifest(scene)["jobs"] if not any(j["errors"])}
    paths=[comparison/f"archived_{i:03d}_{label}.json" for i,label in pairs]
    output.mkdir()
    save_json(output/"protocol.json",dict(source_files={p.name:digest(p) for p in paths},
        source_protocol_sha256=digest(comparison/"protocol.json"), split_sha256=digest(data/"progress.json"),
        trained_model_rerun=False,source_command_replay_only=True,no_change_to_success_results=True))
    sim.initialize_sim()
    ref=sim.reconstruct_reference()
    results=[]
    with sim.extended_lift():
        env=sim.get_env(scene_dir/"scene")
        try:
            for (ident,label),file,declared in zip(pairs,paths,summary,strict=True):
                source=load(file)
                if source["result"]!=declared or declared["actor"]!=jobs[ident]["actor"]:
                    raise ValueError("Stored result changed or belongs to a different actor")
                steps=source["frames"]
                accepted=next((i for i,f in enumerate(steps) if not f["completed_guard_step"]),len(steps))
                row=rows[ident]
                job=dict(jobs[ident],rollout_seed=nominal[jobs[ident]["actor"]]["rollout_seed"])
                checks=[]
                try:
                    with np.load(data/row["file"],allow_pickle=False) as ep:
                        limit=min(60,accepted,len(ep["state"])-1)
                        if limit==0:
                            raise ValueError("No guard-accepted command prefix")
                        with restore_collection_start(env,sim,ref,row,data,rows,ep,checks,base_hold=False):
                            result=replay(env,job,ref,scene,steps,ep,limit)
                    result["matched_recorded_prefix"]=True
                except (ValueError,sim.Rejected) as exc:
                    result=dict(matched_recorded_prefix=False,error=str(exc))
                result.update(id=ident,label=label,initial_check=checks[-1] if checks else None)
                save_json(output/file.name,result)
                results.append({k:v for k,v in result.items() if k!="measured_arm"})
                save_json(output/"summary.json",results)
        finally:
            env.close()
    save_json(output/"finished.json",dict(trials=len(results),reproduced=sum(r["matched_recorded_prefix"] for r in results),
        full_60_step_pairs=sum(all(r.get("covered_full_60_steps") for r in results if r["id"]==i)
                               for i in protocol["archived_ids"])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","comparison","output"):
        p.add_argument(f"--{name}",required=True,type=Path)
    main(**vars(p.parse_args()))
