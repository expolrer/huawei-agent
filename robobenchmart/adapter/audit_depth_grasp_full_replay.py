"""Audit full captured episodes, including downstream stock movement."""

import argparse
import json
from pathlib import Path
import signal

import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import save_json
from diagnose_depth_grasp_arrival import training_tuck
from diagnose_depth_grasp_matched import RestoreMismatch, restore_collection_start
from evaluate_depth_grasp_sequence import (FutureRows,MAX_FUTURE_ROTATION_DEG,MAX_FUTURE_SHIFT_M,
                                           actor_pose,pose_delta)
from train_depth_grasp_dit import preparation_exclusions, verified_recaptures
from train_depth_grasp_phase_bc import digest, read_cohort
from verify_depth_grasp_recaptures import replay


def replay_original(env, actors, job, ep, lane, limit=None, stock_series=None):
    obs,target,shelf,slot,body,_=actors
    objects=env.unwrapped.actors["products"]
    visible=[j for j in lane if j["row"]>=job["row"]]
    future=FutureRows(objects,visible)
    future.watch_after(visible,0)
    moved_at=None
    substep=0

    class AuditCapture(sim.Capture):
        def monitor(self):
            nonlocal moved_at,substep
            super().monitor()
            substep+=1
            if moved_at is None:
                try:
                    future.check()
                except sim.Rejected as e:
                    moved_at=dict(step=len(self.events)+1,substep=substep,phase=self.phase,error=str(e))
            else:
                future.check(enforce=False)
            if stock_series is not None:
                stock_series.append({name:actor_pose(objects[name]) for name in future.pending})

    outcome="replay_verified"
    error=None
    state_peak=0.
    with AuditCapture(env,obs,target,shelf,slot,retain_frames=False,body_target=body) as cap:
        cap.register_rear(job)
        stationary=sim.collect.arm_state(cap.unwrapped,cap.joint_names)
        idle_grip=float(np.clip((stationary[7]-.02)/.03,-1.,1.))
        if limit is not None:
            cap.strict_preparation=True
        max_steps=len(ep["action"]) if limit is None else limit
        try:
            for i in range(max_steps):
                if limit is None:
                    cmd=ep["action"][i]
                    cap.phase=int(ep["phase"][i])
                    position=sim.collect.arm_state(cap.unwrapped,cap.joint_names)
                    difference=float(np.max(np.abs(position-ep["state"][i])))
                    state_peak=max(state_peak,difference)
                    if not np.isfinite(difference) or difference>1e-5:
                        outcome="state_alignment_lost"
                        error=f"Recorded state mismatch before action {i+1}: {difference}"
                        break
                    cap.tick(cmd[:7],float(cmd[7]))
                    if cap.phase>=2 and not cap.events[-1]["held"]:
                        raise sim.Rejected(f"Target not held in recorded phase {cap.phase}")
                else:
                    cap.tick(stationary[:7],idle_grip)
            if limit is None and outcome=="replay_verified":
                sim.verify_held_exit(cap)
                if moved_at is not None:
                    outcome="future_stock_motion"
        except sim.Rejected as e:
            outcome="physical_guard_rejected"
            error=str(e)
        return dict(outcome=outcome,error=error,steps=len(cap.events),first_future_motion=moved_at,
                    future_pose_peaks_m_deg=future.peaks,
                    start_stock={k:[p.tolist(),q.tolist()] for k,(p,q) in future.reference.items()},
                    max_pre_step_state_error=state_peak,retained_through_exit=outcome in
                    {"replay_verified","future_stock_motion"} and limit is None,
                    contacts=sorted(cap.contacts),base_drift_m=cap.max_base_drift,lift_drift_m=cap.max_lift_drift)


def compare_stock_series(active,idle):
    if len(active)!=len(idle) or not active:
        raise ValueError("Paired traces require the full same number of control steps")
    peaks={name:[0.,0.] for name in active[0]}
    first=None
    for i,(observed,anchor) in enumerate(zip(active,idle),1):
        if observed.keys()!=peaks.keys() or anchor.keys()!=peaks.keys():
            raise ValueError("Paired traces differ in observed physical actors")
        for name,pose in observed.items():
            shift,angle=pose_delta(anchor[name],pose)
            peaks[name]=[max(peaks[name][0],shift),max(peaks[name][1],angle)]
            if first is None and (shift>MAX_FUTURE_SHIFT_M or angle>MAX_FUTURE_ROTATION_DEG):
                first=dict(substep=i,actor=name,translation_m=shift,rotation_deg=angle)
    return dict(full_paired_substeps=len(active),differential_peaks_m_deg=peaks,first_difference=first)


def main(run,audit,replay_report,recaptures,output,resolve_audit=None,continue_audit=None):
    data=run/"verified_pilot50/verified_episodes"
    train,validation=read_cohort(data)
    excluded=preparation_exclusions(data,audit,train)
    replacements=verified_recaptures(data,audit,replay_report,train,excluded)
    ready={r["id"] for r in json.loads((audit/"summary.json").read_text()) if r["matched_first_frame"]
           and not r["unscored_preparation_exceeds_guards"]}
    safe_train=[r for r in train if r["job"]["id"] not in excluded]
    safe_val=[r for r in validation if r["job"]["id"] in ready]
    if len(safe_train)!=36 or len(replacements)!=3 or len(safe_val)!=7:
        raise ValueError("Expected the current 39-episode fit and seven clean validation starts")
    rows={r["job"]["id"]:r for r in train+validation}
    captures={r["id"]:r for r in json.loads((recaptures/"summary.json").read_text()) if r["recapture_accepted"]}
    verified=json.loads(replay_report.read_text())
    if digest(recaptures/"summary.json")!=verified["recapture_summary_sha256"]:
        raise ValueError("Source of recollected actions changed after certification")
    if set(replacements)!=set(captures) or any(captures[i]["recording"]["sha256"]!=r["sha256"]
                                               or r["job"]["row"]!=3 for i,r in replacements.items()):
        raise ValueError("Expected the three verified last-row recollections")
    tuck_id,tucked=training_tuck(data,safe_train)
    rec_protocol=json.loads((recaptures/"protocol.json").read_text())
    if tuck_id!=rec_protocol["tuck_training_episode"]:
        raise ValueError("Recollected tuck reference changed")
    scene_dir=Path(sim.SCENE_ROOT)
    scene=json.loads((scene_dir/"manifest.json").read_text())
    ordered=safe_train+list(replacements.values())+safe_val
    audit_basis={}
    basis=resolve_audit or continue_audit
    if basis:
        proof=json.loads((basis/"protocol.json").read_text())
        prior=json.loads((basis/"summary.json").read_text())
        terminal=basis/"finished.json"
        if resolve_audit:
            valid_scope=(json.loads(terminal.read_text())=={"cases":len(ordered),"train":39,"validation":7}
                         and len(prior)==len(ordered))
        else:
            valid_scope=(not terminal.exists() and 0<len(prior)<len(ordered))
        audit_basis={r["id"]:r for r in prior}
        if (proof["protocol"]!="recorded_full_action_guard_audit_v1"
                or proof["original_progress_sha256"]!=digest(data/"progress.json")
                or proof["replay_report_sha256"]!=digest(replay_report)
                or not valid_scope or len(audit_basis)!=len(prior)
                or any(x["id"]!=r["job"]["id"] or x["sha256"]!=r["sha256"] for x,r in zip(prior,ordered))):
            raise ValueError("Audit continuation needs the exact same locked ordered episode prefix")
    output.mkdir()
    save_json(output/"protocol.json",dict(protocol="recorded_full_action_guard_audit_v1",read_only_source=True,
        original_progress_sha256=digest(data/"progress.json"),replay_report_sha256=digest(replay_report),
        training_ids=sorted([r["job"]["id"] for r in safe_train]+list(replacements)),
        validation_ids=sorted(r["job"]["id"] for r in safe_val),
        first_future_motion_evidence_only=basis is None,compares_same_start_idle_for_suspect_future_motion=True,
        prior_audit_sha256=digest(basis/"summary.json") if basis else None,
        resumed_partial_audit=continue_audit is not None))
    sim.initialize_sim()
    signal.signal(signal.SIGALRM,sim.planning_timeout)
    ref=sim.reconstruct_reference()
    results=[]
    with sim.extended_lift():
        env=sim.get_env(scene_dir/"scene")
        try:
            for original in ordered:
                job=original["job"]
                ident=job["id"]
                previous=audit_basis.get(ident)
                if previous is not None and previous["outcome"]!="future_stock_motion":
                    results.append(previous)
                    save_json(output/"summary.json",results)
                    continue
                print("FULL_REPLAY_START",ident,job["split"],job["sku"],flush=True)
                evidence=dict(id=ident,split=job["split"],sku=job["sku"],row=job["row"],sha256=original["sha256"],
                              recollected=ident in replacements)
                with np.load(data/original["file"],allow_pickle=False) as source:
                    if ident in replacements:
                        ep={k:source[k] for k in source.files}
                        if hasattr(sim.mplib,"set_global_seed"):
                            sim.mplib.set_global_seed(rec_protocol["fixed_seed"])
                        try:
                            evidence.update(replay(env,ref,scene,captures[ident],ep,tucked),outcome="replay_verified")
                        except sim.Rejected as e:
                            evidence.update(outcome="recollection_reverification_failed",error=str(e))
                    else:
                        ep={k:source[k] for k in ("action","state","phase","slot_in_arm","head_depth_raw_mm","head_mask")}
                        starts=[]
                        lane=sorted([j for j in scene["placement_records"] if (j["level"],j["column"])==
                                     (job["level"],job["column"])],key=lambda j:j["row"])
                        try:
                            with restore_collection_start(env,sim,ref,original,data,rows,ep,starts,base_hold=False):
                                actors=sim.prepare_exposed_slot(env,job,ref,scene)
                                active=[] if basis else None
                                evidence.update(replay_original(env,actors,job,ep,lane,stock_series=active))
                                motion=evidence["first_future_motion"]
                                if previous is not None and motion is None and evidence["retained_through_exit"]:
                                    evidence["outcome"]="stock_motion_not_reproduced"
                                if basis and motion is not None and evidence["retained_through_exit"]:
                                    idle_series=[]
                                    actors=sim.prepare_exposed_slot(env,job,ref,scene)
                                    idle=replay_original(env,actors,job,ep,lane,limit=len(ep["action"]),
                                                         stock_series=idle_series)
                                    idle["same_start_stock"]=evidence["start_stock"]==idle["start_stock"]
                                    evidence["matched_idle"]=idle
                                    if idle["same_start_stock"] and idle["outcome"]=="replay_verified":
                                        diff=compare_stock_series(active,idle_series)
                                        diff["full_paired_steps"]=idle["steps"]
                                        evidence["paired_action_vs_idle"]=diff
                                        evidence["outcome"]=("future_stock_motion" if diff["first_difference"] else
                                                             "baseline_motion_only")
                                elif motion is not None:
                                    actors=sim.prepare_exposed_slot(env,job,ref,scene)
                                    idle=replay_original(env,actors,job,ep,lane,limit=motion["step"])
                                    idle["same_start_stock"]=evidence["start_stock"]==idle["start_stock"]
                                    evidence["matched_idle"]=idle
                            evidence["initial_check"]=starts
                        except RestoreMismatch as e:
                            evidence.update(outcome="initial_alignment_lost",error=str(e),initial_check=starts)
                if previous is not None:
                    evidence["baseline_audit_first_motion"]=previous.get("first_future_motion")
                results.append(evidence)
                save_json(output/"summary.json",results)
                print("FULL_REPLAY_RESULT",json.dumps(evidence),flush=True)
        finally:
            env.close()
    save_json(output/"finished.json",dict(cases=len(results),train=sum(r["split"]=="train" for r in results),
        validation=sum(r["split"]=="validation" for r in results)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("run","audit","replay-report","recaptures","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--resolve-audit",type=Path)
    mode.add_argument("--continue-audit",type=Path)
    main(**vars(p.parse_args()))
