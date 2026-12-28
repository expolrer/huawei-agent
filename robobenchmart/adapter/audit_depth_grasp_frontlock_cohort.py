"""Offline cross-column audit: same v1 tracker, independent masks, continuous inventory ledger."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import numpy as np

from audit_depth_grasp_frontlock import blind, plan_xz, score, sha
from depth_grasp_frontlock import world_slot
from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_frontlock_handoff import PickCounter, observe_pick
from depth_grasp_guarded_frontlock import precontact_admission
from score_depth_grasp_frontlock_stock import verify_steps
from verify_depth_grasp_lane_evidence import verify_pass


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write(p,record):
    with p.open("x",encoding="utf8") as f:
        json.dump(record,f,allow_nan=False)


def six_true_at_image(steps,i):
    # Camera image i is BEFORE command i+1, so trace step i is its latest feedback.
    return i>=6 and all(f["completed_guard_step"] and not f["contacts"] and f["event"]["held"]
                        and not f["event"]["target_neighbor_contact"] and f["event"]["clearance_m"]>=.017
                        for f in steps[i-6:i])


def sealed_predictions(seal):
    path=seal/"blind_manifest.json"
    record=read(path)
    if record["used_truth"] is not False or record["commands_sent"]!=0:
        raise ValueError("Expected blind, non-executing predictions")
    rows={x["sha256"]:x for x in record["records"] if x["group"]=="train"}
    if len(rows)!=39:
        raise ValueError("Incomplete frozen prediction cohort")
    return path,rows


def read_prediction(seal,rec,source,j):
    stream=seal/rec["predictions"]
    if (stream.parent!=seal or sha(stream)!=rec["prediction_sha256"]
            or Path(rec["source"]).resolve()!=source.resolve() or (rec["sku"],rec["row"])!=(j["sku"],j["row"])):
        raise ValueError("Prediction identity changed")
    return [(state,fit,[np.asarray(p,dtype=int) for p in views])
            for state,fit,views in json.loads(gzip.decompress(stream.read_bytes()))]


def independent_violation(step,held,no_neighbor_contact):
    event=step["event"]
    if not step["completed_guard_step"] or step["contacts"] or not event:
        return "independent_guard_failed"
    if no_neighbor_contact and event["target_neighbor_contact"]:
        return "independent_neighbor_contact"
    if held and not event["held"]:
        return "independent_hold_lost"
    return None


def continuous_lock_violation(pred,steps,envelope,removed,*,no_neighbor_contact=False):
    """Playback: only the already executed step supplies independent grip evidence."""
    if not pred or len(pred)!=len(steps):
        raise ValueError("Visual lock and control feedback must share the evaluation clock")
    held=False
    for i,(mode,fit,_) in enumerate(pred):
        if i:
            previous=steps[i-1]
            issue=independent_violation(previous,held,no_neighbor_contact)
            if issue:
                return dict(frame=i,reason=issue)
            held=previous["event"]["held"]
        if mode!="observed" or fit is None or not np.isfinite(fit).all():
            return dict(frame=i,reason="visual_lock_not_observed")
        if not held:
            reason=precontact_admission(envelope,fit,removed)
            if reason!="depth_consistent":
                return dict(frame=i,reason=reason)
    final=independent_violation(steps[-1],held,no_neighbor_contact)
    return dict(frame=None,after_final_command=len(steps),reason=final) if final else None


def run(folder,old,out,frozen=None,continuous_lock=False,no_neighbor_contact=False):
    if continuous_lock and frozen is None:
        raise ValueError("The combined replay requires the sealed visual inputs")
    if no_neighbor_contact and not continuous_lock:
        raise ValueError("The strict contact challenge requires continuous replay")
    original=folder/"training_manifest.json"
    if sha(original)!="6ad4ccd6c3fc02dce6d796dae836abe729a89bdfbf82aebcc06d07dec839edd6":
        raise ValueError("Wrong training manifest")
    manifest=read(original)
    cap=folder/"capture_protocol.json"
    scene=folder/"manifest.json"
    if sha(cap)!=manifest["capture_protocol_sha256"] or sha(scene)!=read(cap)["source_scene_sha256"]:
        raise ValueError("Wrong physical capture or plan")
    plan=old/"planogram.json"
    if sha(plan)!="e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be":
        raise ValueError("Wrong planogram")
    graph=read(plan)["graph"]
    catalog={x["sku"]:x for vals in read(scene)["per_level_catalog"].values() for x in vals}
    holdout={tuple(k) for k in read(cap)["excluded_validation_columns"]}
    group=defaultdict(list)
    for rec in manifest["examples"]:
        j=rec["job"]
        if j["split"]!="train" or (j["level"],j["column"]) in holdout:
            raise ValueError("Holdout leakage")
        path=Path(rec["file"]).name
        files=[x for root in (old,folder) if (x:=root/path).exists()]
        if len(files)!=1 or sha(files[0])!=rec["sha256"]:
            raise ValueError("Missing/unverified input: "+path)
        group[(j["level"],j["column"])].append((j,rec,files[0]))
    if len(group)!=13 or any([j["row"] for j,_,_ in rows]!=[1,2,3] for rows in group.values()):
        raise ValueError("Incomplete set of original training columns")
    if frozen is not None:
        seal,predictions=sealed_predictions(frozen)
        if set(predictions)!={rec["sha256"] for rows in group.values() for _,rec,_ in rows}:
            raise ValueError("Frozen predictions and training hashes disagree")
    out.mkdir()
    receipts=[]
    for (level,col),examples in sorted(group.items()):
        sku=examples[0][0]["sku"]
        # Never use the current column as its own calibration donor.
        donor=old/"geometry"/("level_2_column_03.json" if sku=="PearCiderBottle" else "level_4_column_06.json")
        cal=read(donor)
        if sku==cal["sku"]:
            raise ValueError("Test column supplied its own slot reference")
        slot=world_slot(cal["rows"][0]["initial_fingerprint"]["slot"],plan_xz(graph,cal["sku"]),plan_xz(graph,sku))
        spec=catalog[sku]
        env=SlotEnvelope(spec["diameter_m"],spec["first_row_setback_m"])
        name=f"level_{level}_column_{col:02}"
        lane=read(folder/(name+".json"))
        for n,r in enumerate(lane["rows"],1):
            if r["trace"]!=f"lane_row_{n}_trace.json":
                raise ValueError("Unexpected source trace")
            r["trace"]=name+f"_row_{n}_trace.json"
        limits={"maximum_future_translation_m":.002,"maximum_future_rotation_deg":2.,"maximum_base_rotation_deg":1.}
        # This certifies the archived reference, not the camera algorithm.
        verify_pass(folder,[j for j,_,_ in examples],lane,limits)
        counter=PickCounter(bind_attempts=continuous_lock)
        results=[]
        for j,rec,path in examples:
            row=j["row"]
            active=counter.block is None
            pred=(blind(path,slot) if frozen is None else
                  read_prediction(frozen,predictions[rec["sha256"]],path,j))
            sensor=[(fit if mode=="observed" else None,[len(x) for x in pix]) for mode,fit,pix in pred]
            with np.load(path,allow_pickle=False) as data:
                wrist=(data["wrist_cam2world_gl"][:,:3,3]-slot[:3,3])@slot[:3,:3]
                witness=observe_pick(sensor,wrist[:,:2],data["state"][:,7],env,counter.removed if active else None)
            # Predictions and candidate exits for this row are fixed before consulting truth.
            scores=score(path,pred)
            pick=lane["rows"][row-1]
            if pick["recording"]["sha256"]!=rec["sha256"] or len(pred)!=rec["frames"]:
                raise ValueError("Different episode from sealed trace")
            trace=folder/pick["trace"]
            steps=read(trace)["steps"]
            with np.load(path,allow_pickle=False) as data:
                verify_steps(data,steps)
            first=witness["first_witness_frame"]
            early=[i for i,s in enumerate(witness["witness"]) if s and not six_true_at_image(steps,i)]
            terminal_ok=six_true_at_image(steps,len(pred)-1)
            # An independent prior-pick completion is required even on these expert-positive recordings.
            completion=bool(pick["held_clear"] and (row==3 or pick["retired_after_verified_exit"]))
            lock_issue=None
            visual_attempt=exit_attempt=None
            if continuous_lock and active:
                visual_attempt=predictions[rec["sha256"]]["sha256"]
                exit_attempt=pick["recording"]["sha256"]
                counter.begin(row,visual_attempt)
                lock_issue=continuous_lock_violation(pred,steps,env,counter.removed,
                                                     no_neighbor_contact=no_neighbor_contact)
                if lock_issue:
                    counter.reject(visual_attempt,lock_issue["reason"])
                completion=completion and terminal_ok and not early
            advanced=active and counter.resolve(admitted=witness["admission"]=="depth_consistent",
                        terminal_witness=witness["terminal_witness"], independently_verified_exit=completion,
                        visual_attempt=visual_attempt,exit_attempt=exit_attempt)
            later=[x["actor"] for x in lane["rows"][row:]]
            stock=lane["initial_future_poses"]
            maxerr=None; minmargin=None; farther=[]; frames=[]
            def local(x):
                return ((np.asarray(x)-slot[:3,3])@slot[:3,:3])[:2]
            for i,(mode,fit,pix) in enumerate(pred):
                margin=error=None
                if fit is not None:
                    target=steps[i-1]["target_xyz"] if i else stock[j["actor"]][0]
                    centre=np.asarray(fit[:2])
                    error=float(np.linalg.norm(centre-local(target))*1000+ (2 if row>1 and i==0 else 0))
                    maxerr=error if maxerr is None else max(maxerr,error)
                    if later:
                        lower=min(np.linalg.norm(centre-local(stock[actor][0]))*1000-
                                  pick["future_pose_peaks_m_deg"][actor][0]*1000 for actor in later)
                        margin=float(lower-error)
                        minmargin=margin if minmargin is None else min(margin,minmargin)
                        if margin<=0:
                            farther.append(i)
                frames.append(dict(**scores["frames"][i],target_origin_xy_error_upper_mm=error,
                                   rear_margin_lower_mm=margin,visible_exit=witness["witness"][i]))
            result=dict(row=row,frames=len(pred),episode_sha256=rec["sha256"],trace_sha256=sha(trace),
                         counts=scores["counts"],all_mask_supported=scores["supported_all_frames"],admission=witness["admission"],
                         evaluated_in_chain=active,first_witness_frame=first,terminal_witness=witness["terminal_witness"],
                         premature_witness_frames=early,archived_image_terminal_held_clear=terminal_ok,
                         continuous_lock_violation=lock_issue,
                         ledger_advanced=advanced,blocked=counter.block,max_target_xy_error_mm=maxerr,
                         min_rear_margin_lower_mm=minmargin,not_certified_closer_than_rear=farther)
            if continuous_lock:
                result.update(visual_attempt=visual_attempt,exit_attempt=exit_attempt)
            results.append(result)
            write(out/(name+f"_row_{row}.json"),frames)
        receipts.append(dict(sku=sku,level=level,column=col,anchor_sha256=sha(donor),verified_expert=True,
                             conditional_exits=counter.removed,block=counter.block,rows=results))
        write(out/(name+".json"),receipts[-1])
        print(sku,counter.removed,counter.block,[r["counts"] for r in results],flush=True)
    total=Counter()
    for lane in receipts:
        for r in lane["rows"]:
            total.update(r["counts"])
    files=("depth_grasp_frontlock.py","audit_depth_grasp_frontlock.py","depth_grasp_frontlock_admission.py",
           "depth_grasp_frontlock_handoff.py","audit_depth_grasp_frontlock_cohort.py")
    result=dict(protocol="frozen_trunk_tracker_train13_conditional_handoff_v2",source_sha256=sha(original),
                code_sha256={f:sha(Path(__file__).with_name(f)) for f in files},columns=13,
                no_commands=True,counts=total,complete_conditional_lanes=sum(l["conditional_exits"]==3 for l in receipts),
                meaning="Archived independent exit event required; camera witness is neither full mesh clearance nor a physical grip",
                lanes=receipts)
    if frozen is not None:
        result.update(protocol="frozen_predictions_train13_conditional_handoff_v3",
                      blind_manifest_sha256=sha(seal))
    if continuous_lock:
        result.update(protocol="frozen_predictions_train13_continuous_lock_and_bound_handoff_v5",
                      meaning="Archived replay only. Earlier executed guard/held evidence gates identity checks; "
                              "continuous visual lock, end witness and independent exit must all pass.",
                      no_neighbor_contact_challenge=no_neighbor_contact,
                      evaluated=sum(r["evaluated_in_chain"] for lane in receipts for r in lane["rows"]),
                      retired=sum(lane["conditional_exits"] for lane in receipts))
        result["code_sha256"]["depth_grasp_guarded_frontlock.py"]=sha(
            Path(__file__).with_name("depth_grasp_guarded_frontlock.py"))
    write(out/"summary.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("folder","old","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--frozen",type=Path)
    p.add_argument("--continuous-lock",action="store_true")
    p.add_argument("--no-neighbor-contact",action="store_true")
    a=p.parse_args()
    run(a.folder,a.old,a.out,a.frozen,a.continuous_lock,a.no_neighbor_contact)
