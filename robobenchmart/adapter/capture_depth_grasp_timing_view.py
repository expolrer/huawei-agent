"""Recapture the observed aftermath of a sealed timing-only intervention."""

from collections import defaultdict
from pathlib import Path
import shutil

import numpy as np

from depth_grasp_contract import save_json
from depth_grasp_early_close import intervention_window
from depth_grasp_target_anchor import digest, load


PROTOCOL="verified_later_row_gripper_timing_replacement_v1"


def sealed_candidates(source, rebuilt, lanes):
    manifest=rebuilt/"training_manifest.json"
    p,s,f=(load(source/name) for name in ("protocol.json","summary.json","finished.json"))
    if (p["protocol"]!="replay_early_close_only_v1" or p["source_manifest_sha256"]!=digest(manifest)
            or not p["same_arm_and_total_steps"] or not p["preserves_original_gripper_ramp"]
            or not f["complete"] or f["promoted"] or f["training_records_written"]
            or f["attempts"]!=len(s) or not f["verified"]==len(s)
            or p["candidates"]!=[x["candidate"] for x in s]):
        raise ValueError("Expected the sealed timing-only physical controls")
    by_actor={j["actor"]:(lane,j) for lane in lanes for j in lane}
    records={x["job"]["actor"]:x for x in load(manifest)["examples"]}
    chosen={}
    for trial in s:
        c=trial["candidate"]
        lane,job=by_actor[c["actor"]]
        if (not trial["accepted"] or job["row"]!=c["row"] or job["sku"]!=c["sku"] or job["row"] not in (2,3)
                or records[c["actor"]]["sha256"]!=c["source_episode_sha256"]):
            raise ValueError("Timing candidate is not an approved later-row training example")
        for role in ("reference","early_close"):
            proof=trial[role]["held_clear_rows"]
            if (len(trial[role]["replay"])!=3 or [x["row"] for x in proof]!=[1,2,3]
                    or any(x["minimum_final_clearance_m"]<.017 for x in proof)):
                raise ValueError("Timing candidate needs both original and altered strict exits")
        outcome=trial["early_close"]
        if outcome["expected_mutation_frames"]!=outcome["passed_mutation_frames"]:
            raise ValueError("Incomplete physically tested timing window")
        first=lane[0]
        key=first["level"],first["column"]
        if key not in chosen or c["row"]<chosen[key]["row"]:
            chosen[key]=c
    return dict(protocol=PROTOCOL,candidates=[chosen[key] for key in sorted(chosen)],source_path=str(source),
                source_hashes={name:digest(source/name) for name in ("protocol.json","summary.json","finished.json")},
                base_manifest_sha256=digest(manifest),no_training=True,not_promoted=True)


def synchronized_arrays(job, original, live_frames, opening, candidate):
    from align_depth_grasp_opening import OPENING_STEPS, prepend_opening

    expected={k:original[k].copy() for k in ("phase","action")}
    if job["actor"]==candidate["actor"]:
        start,end,curve=intervention_window(candidate,expected["phase"],expected["action"])
        expected["phase"][start:end]=1
        expected["action"][start:end,7]=curve
    if ([len(live_frames),len(opening)]!=[len(original["action"]),OPENING_STEPS if job["row"]==3 else 0]
            or any(row.keys()!=original.keys() for row in live_frames)):
        raise ValueError("Timing variant is missing a synchronized observation or opening step")
    arrays={k:np.stack([frame[k] for frame in live_frames]) for k in original}
    if any(arrays[k].shape!=x.shape or arrays[k].dtype!=x.dtype for k,x in original.items()):
        raise ValueError("Timing variant changed its recording schema")
    if any(not np.array_equal(arrays[k],v) for k,v in expected.items()):
        raise ValueError("Timing variant changed arm commands, phases or non-intervened gripper actions")
    return prepend_opening(arrays,opening,20) if opening else arrays


def identical_replay(a,b):
    return a.keys()==b.keys() and all(x.shape==b[k].shape and x.dtype==b[k].dtype and
        (np.allclose(x,b[k],rtol=0.,atol=1.e-5) if x.dtype.kind=="f" else np.array_equal(x,b[k]))
        for k,x in a.items())


def strict_lane_receipt(proof, jobs):
    measurements=proof["held_clear_rows"]
    if (len(jobs)!=3 or [row["row"] for row in measurements]!=[1,2,3] or len(proof["rows"])!=3
            or proof["passed_mutation_frames"]!=proof["expected_mutation_frames"]):
        return False
    for i,(r,m,job) in enumerate(zip(proof["rows"],measurements,jobs,strict=True)):
        rear=r["next_stock_max_m_deg"]
        if ((r["row"],r["actor"])!=(job["row"],job["actor"])
                or set(rear)!={j["actor"] for j in jobs[i+1:]}
                or not .017<=m["minimum_final_clearance_m"]<np.inf
                or not 0.<=m["max_base_drift_m"]<=.012 or not 0.<=m["max_lift_drift_m"]<=.006
                or any(not 0.<=d<=.002 or not 0.<=a<=2. for d,a in rear.values())):
            return False
    return True


def capture(make_env,lanes,ref,scene,tucked,output,rebuilt,plan,seed):
    import collect_depth_grasp_pilot as sim
    from assemble_depth_grasp_cohort import validate_episode
    from collect_depth_grasp_uninterrupted import replay

    collection=rebuilt/"collection"
    by_actor={j["actor"]:lane for lane in lanes for j in lane}
    approved={r["job"]["actor"]:r for r in load(rebuilt/"training_manifest.json")["examples"]}
    recordings=[]
    results=[]
    for candidate in plan["candidates"]:
        if shutil.disk_usage(output).free<12*1024**3:
            raise OSError("Disk reserve is below 12 GiB")
        lane=by_actor[candidate["actor"]]
        key=lane[0]["level"],lane[0]["column"]
        folder=collection/f"level_{key[0]}_column_{key[1]:02d}"
        proof=load(folder/"lane.json")
        by_pass=defaultdict(dict)
        result=dict(candidate=candidate,accepted=False)

        def collect(job,record,original,new,opening):
            by_pass[stage][job["actor"]]=(job,record,synchronized_arrays(job,original,new,opening,candidate))

        try:
            for stage in ("capture","independent_replay"):
                sim.mplib.set_global_seed(seed)
                env=make_env()
                result[stage]={}
                try:
                    proof_rows=replay(env,lane,ref,scene,tucked,proof,folder,early_close=candidate,
                                      replay_audit=result[stage],on_verified_timing_variant=collect)
                    result[stage]["rows"]=proof_rows
                    if not strict_lane_receipt(result[stage],lane):
                        raise ValueError("Did not finish the immutable physical retiming")
                finally:
                    env.close()
            a,b=(by_pass[x] for x in ("capture","independent_replay"))
            if (a.keys()!=b.keys() or [r[0]["row"] for r in a.values()]!=list(range(candidate["row"],4))
                    or any(not identical_replay(a[k][2],b[k][2]) or a[k][1]!=b[k][1] for k in a)):
                raise ValueError("Retimed observations or physical evidence failed independent replay")
            result["replacements"]=[]
            for job,record,arrays in a.values():
                original=approved[job["actor"]]
                training_job=original["job"]
                if training_job["split"]!="train" or original["sha256"]!=record["sha256"]:
                    raise ValueError("Timing variant must replace the original registered training example")
                path=output/"episodes"/f"row_{training_job['id']}.npz"
                with path.open("xb") as file:
                    np.savez_compressed(file,**arrays)
                saved=dict(record,job=training_job,file=str(path),base_sha256=record["sha256"],
                           frames=len(arrays["action"]),sha256=digest(path))
                validate_episode(saved,path)
                result["replacements"].append(saved)
            result["accepted"]=True
            recordings.extend(result["replacements"])
        except ValueError as e:
            result.update(error=str(e),failed_stage=stage)
        results.append(result)
        save_json(output/"summary.json",results)
    done=all(x["accepted"] for x in results) and len(results)==len(plan["candidates"])
    receipt=dict(attempted=len(results),passed=sum(x["accepted"] for x in results),complete=done,
                 training_started=False,promoted=False,summary_sha256=digest(output/"summary.json"))
    if done:
        view=output/"timing_replacements.json"
        save_json(view,dict(protocol=PROTOCOL,replacements=recordings,protocol_sha256=digest(output/"protocol.json"),
                            summary_sha256=receipt["summary_sha256"],replace_not_append=True))
        receipt["training_view_sha256"]=digest(view)
    save_json(output/"finished.json",receipt)


def read_view(rebuilt, base, validation, root):
    """Return only a complete replacement view, never append duplicate timing labels."""
    from align_depth_grasp_opening import OPENING_STEPS
    from assemble_depth_grasp_cohort import validate_episode

    plan_path=root/"protocol.json"
    summary_path=root/"summary.json"
    view_path=root/"timing_replacements.json"
    p,s,v,end=(load(path) for path in (plan_path,summary_path,view_path,root/"finished.json"))
    original=load(rebuilt/"training_manifest.json")["examples"]
    lanes=load(rebuilt/"collection/protocol.json")["lanes"]
    selected=sealed_candidates(Path(p["source_path"]),rebuilt,lanes)
    if (selected!= {k:p[k] for k in selected} or not selected["candidates"] or not p["independent_replay_required"]
            or v["protocol"]!=PROTOCOL or not v["replace_not_append"]
            or v["protocol_sha256"]!=digest(plan_path) or not v["summary_sha256"]==end["summary_sha256"]==digest(summary_path)
            or not end["complete"] or end["promoted"] or end["training_started"]
            or end["training_view_sha256"]!=digest(view_path) or not end["attempted"]==end["passed"]==len(s)
            or [x["candidate"] for x in s]!=selected["candidates"] or any(not x["accepted"] for x in s)
            or v["replacements"]!=[r for x in s for r in x["replacements"]]):
        raise ValueError("Timing training view does not match the independently verified full capture")
    protected={(r["job"]["level"],r["job"]["column"]) for r in validation}
    raw={r["job"]["actor"]:r for r in original}
    aligned={r["job"]["actor"]:r for r in base}
    if len(aligned)!=len(base) or set(raw)!=set(aligned) or any(raw[k]["job"]!=aligned[k]["job"] for k in raw):
        raise ValueError("Timing replacements require the exact opening-aligned training base")
    replacements={}
    episodes=(root/"episodes").resolve(strict=True)
    for group in s:
        candidate=group["candidate"]
        job=raw[candidate["actor"]]["job"]
        key=job["level"],job["column"]
        affected=[r["job"]["actor"] for r in original if
                  (r["job"]["level"],r["job"]["column"])==key and r["job"]["row"]>=job["row"]]
        jobs=next(lane for lane in lanes if (lane[0]["level"],lane[0]["column"])==key)
        if (key in protected or not all(raw[x["actor"]]["job"]["split"]=="train" for x in jobs)
                or set(affected)!={r["job"]["actor"] for r in group["replacements"]}):
            raise ValueError("Timing view touched validation or missed an affected later pick")
        for role in ("capture","independent_replay"):
            if not strict_lane_receipt(group[role],jobs):
                raise ValueError("Timing view did not preserve full verified three-row physics")
        for r in group["replacements"]:
            j=r["job"]
            name=j["actor"]
            path=Path(r["file"]).resolve(strict=True)
            if (name in replacements or j!=raw[name]["job"] or r["base_sha256"]!=raw[name]["sha256"]
                    or r["frames"]!=raw[name]["frames"]+(OPENING_STEPS if j["row"]==3 else 0)
                    or not path.is_relative_to(episodes) or digest(path)!=r["sha256"]):
                raise ValueError("Timing replacement escaped or changed its verified lineage")
            validate_episode(r,path)
            replacements[name]=r
    return [replacements.get(r["job"]["actor"],r) for r in base],digest(view_path)
