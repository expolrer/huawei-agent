"""Collect fresh expert suffixes from verified off-trajectory simulator states."""

import shutil

from depth_grasp_contract import save_json
from depth_grasp_recovery_prefix import (EARLY_EPISODE_OFFSET, LATE_COLLECTION, LATE_EPISODE_OFFSET,
                                         LATE_HANDOFF_COLLECTION, POSE_COLLECTION, POSE_EPISODE_OFFSET, prefix_steps)
from depth_grasp_target_anchor import digest, load


def accepted_records(lane, captured, checked, trial, aligned_third, *, late=False, aligned_first=None, pose=False):
    rows=captured["rows"]
    if (not captured["completed_without_prior_row_disturbance"] or captured["reset_after_start"]
            or len(rows)!=3 or len(checked)!=3):
        raise ValueError("Corrective data requires an uninterrupted verified three-row rollout")
    paths=[]
    episode_root=(trial/"episodes").resolve(strict=True)
    for job, item, replay in zip(lane,rows,checked,strict=True):
        rec=item.get("recording")
        if (not rec or not item["held_clear"] or item.get("error")
                or job["actor"]!=item["actor"] or item["actor"]!=replay["actor"]
                or job["row"]!=item["row"] or item["row"]!=replay["row"]
                or rec["sha256"]!=replay["sha256"] or rec["frames"]!=replay["frames"]):
            raise ValueError("Independent replay did not verify the recorded controlled trajectory")
        path=(episode_root/rec["file"]).resolve(strict=True)
        if path in paths or not path.is_relative_to(episode_root) or digest(path)!=rec["sha256"]:
            raise ValueError("Verified corrective recording changed or was duplicated")
        paths.append(path)
    from align_depth_grasp_opening import OPENING_STEPS

    aligned=(episode_root/aligned_third["file"]).resolve(strict=True)
    third=rows[2]["recording"]
    if (aligned in paths or not aligned.is_relative_to(episode_root)
            or aligned_third["sha256"]!=digest(aligned) or aligned_third["base_sha256"]!=third["sha256"]
            or aligned_third["frames"]!=third["frames"]+OPENING_STEPS):
        raise ValueError("Corrective third row requires its own independently replayed opening")
    output=[]
    for i,(job,row,path) in enumerate(zip(lane,rows,paths,strict=True)):
        record=dict(row["recording"],file=str(path))
        if i==0 and aligned_first is not None:
            first=(episode_root/aligned_first["file"]).resolve(strict=True)
            if (first in paths or first==aligned or not first.is_relative_to(episode_root)
                    or aligned_first["sha256"]!=digest(first) or aligned_first["base_sha256"]!=checked[0]['sha256']
                    or aligned_first["frames"]!=record["frames"]+aligned_first["prefix_frames"]):
                raise ValueError("Expert handoff view does not match its independently verified tail")
            record.update(file=str(first),frames=aligned_first["frames"],sha256=aligned_first["sha256"])
        if i==2:
            record.update(file=str(aligned),frames=aligned_third["frames"],sha256=aligned_third["sha256"])
        offset=POSE_EPISODE_OFFSET if pose else LATE_EPISODE_OFFSET if late else EARLY_EPISODE_OFFSET
        record.update(job=dict(job,id=offset+job["id"],split="train"),
                      source_job_id=job["id"],role="corrective_expert_suffix" if i==0 else "continuous_after_correction")
        output.append(record)
    return output


def capture(make_env,lanes,ref,scene,tucked,output,candidates,seed):
    import collect_depth_grasp_pilot as sim
    import evaluate_depth_grasp_sequence as sequence
    import numpy as np
    from align_depth_grasp_opening import OPENING_STEPS, prepend_opening
    from assemble_depth_grasp_cohort import validate_episode
    from collect_depth_grasp_uninterrupted import replay

    by_actor={lane[0]["actor"]:lane for lane in lanes}
    mode=load(output/"protocol.json")["protocol"]
    pose=mode==POSE_COLLECTION
    record_handoff=mode in (LATE_HANDOFF_COLLECTION,POSE_COLLECTION)
    late=mode in (LATE_COLLECTION,LATE_HANDOFF_COLLECTION)
    base_capture=sim.Capture
    summary=[]
    for candidate in candidates:
        if shutil.disk_usage(output).free<12*1024**3:
            raise OSError("Disk reserve is below 12 GiB")
        lane=by_actor[candidate["actor"]]
        trial=output/f"level_{lane[0]['level']}_column_{lane[0]['column']:02d}"
        (trial/"episodes").mkdir(parents=True)
        evidence=dict(sku=candidate["sku"],actor=candidate["actor"],accepted=False,replay={})
        opening_record={}
        handoff_record={}

        def store_opening(job, record, frames, opening):
            if job!=lane[2] or opening_record:
                raise ValueError("Only the verified third-row opening can extend corrective training data")
            arrays=prepend_opening(frames,opening,record["control_hz"])
            target=trial/"episodes"/f"row_{job['id']}_opening_verified.npz"
            with target.open("xb") as f:
                np.savez_compressed(f,**arrays)
            count=record["frames"]+OPENING_STEPS
            validate_episode(dict(record,frames=count),target)
            opening_record.update(file=target.name,frames=count,sha256=digest(target),base_sha256=record["sha256"])

        def store_handoff(job, record, frames, samples, trace, transition):
            from depth_grasp_recovery_handoff import prepend_handoff
            if job!=lane[0] or handoff_record:
                raise ValueError("Expected exactly one independently checked first-row handoff")
            arrays=prepend_handoff(frames,samples,trace,transition,record["control_hz"])
            target=trial/"episodes"/f"row_{job['id']}_handoff_verified.npz"
            with target.open("xb") as f:
                np.savez_compressed(f,**arrays)
            count=record["frames"]+len(samples)
            validate_episode(dict(record,frames=count),target)
            handoff_record.update(file=target.name,frames=count,sha256=digest(target),base_sha256=record["sha256"],
                                  prefix_frames=len(samples))

        stage="capture"
        try:
            for stage in ("capture","replay"):
                trace=sequence.install_trace()
                env=None
                try:
                    sim.mplib.set_global_seed(seed)
                    env=make_env()
                    if stage=="capture":
                        result=sequence.run_lane(env,lane,ref,scene,None,tucked,trial/"lane.json",trace,
                            430,True,.003,True,True,record_episodes=trial/"episodes",audit_starts=True,
                            recovery_prefix=candidate)
                        if not result["completed_without_prior_row_disturbance"]:
                            reason=next((r["error"] for r in reversed(result["rows"]) if r.get("error")),None)
                            raise sim.Rejected(result.get("error") or reason or
                                               "Corrective lane did not complete all three picks")
                    else:
                        evidence["replayed_rows"]=replay(env,lane,ref,scene,tucked,result,trial,
                            recovery_prefix=candidate,replay_audit=evidence["replay"],on_opening_replayed=store_opening,
                            on_handoff_replayed=store_handoff if record_handoff else None)
                finally:
                    sim.Capture=base_capture
                    if env is not None:
                        env.close()
            if evidence["replay"].get("verified_recovery_transition_steps")!=prefix_steps(candidate):
                raise ValueError("Independent replay did not verify the model-led approach prefix")
            evidence["recordings"]=accepted_records(lane,result,evidence["replayed_rows"],trial,opening_record,
                                                    late=late,aligned_first=handoff_record if record_handoff else None,
                                                    pose=pose)
            evidence["replayed_third_opening"]=opening_record
            if record_handoff:
                evidence["replayed_first_handoff"]=handoff_record
            evidence["accepted"]=True
        except sim.Rejected as e:
            evidence.update(rejection=str(e),rejected_at=stage)
        except ValueError as e:
            if stage!="replay":
                raise
            evidence.update(rejection=str(e),rejected_at=stage)
        save_json(trial/"acceptance.json",evidence)
        summary.append(evidence)
        save_json(output/"summary.json",summary)
    ready=[r for x in summary if x["accepted"] for r in x["recordings"]]
    manifest=output/"verified_corrective_examples.json"
    save_json(manifest,dict(protocol="verified_corrective_sequences_v2",examples=ready,
        source_protocol_sha256=digest(output/"protocol.json"),summary_sha256=digest(output/"summary.json"),
        independently_replayed=True,not_merged_into_baseline=True,promoted=False))
    save_json(output/"finished.json",dict(attempted=len(summary),verified=len(ready)//3,
        training_view_sha256=digest(manifest),promoted=False,
        no_fit_started=True))
