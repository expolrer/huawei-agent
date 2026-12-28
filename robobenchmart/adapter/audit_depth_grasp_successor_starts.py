"""Separate remaining-stock motion, arm history, and training support at later picks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from audit_depth_grasp_hold_stability import WINDOW
from depth_grasp_target_anchor import digest, load


def pose_gap(a,b):
    pa,qa=map(lambda x:np.asarray(x,dtype=float),a)
    pb,qb=map(lambda x:np.asarray(x,dtype=float),b)
    norms=[np.linalg.norm(q) for q in (qa,qb)]
    if (pa.shape!=(3,) or pb.shape!=(3,) or qa.shape!=(4,) or qb.shape!=(4,)
            or not np.isfinite(np.r_[pa,pb,qa,qb]).all() or not min(norms)>0):
        raise ValueError("Invalid physical stock pose")
    qa=qa/norms[0]
    qb=qb/norms[1]
    # Quaternion sign aliases must not look like different stock rotations.
    angle=np.degrees(4*np.arctan2(min(np.linalg.norm(qa-qb),np.linalg.norm(qa+qb)),
                                  max(np.linalg.norm(qa-qb),np.linalg.norm(qa+qb))))
    return dict(translation_mm=float(1000*np.linalg.norm(pa-pb)),rotation_deg=float(angle))


def arm_vector(raw):
    value=np.asarray(raw,dtype=float)
    if value.shape!=(8,) or not np.isfinite(value).all():
        raise ValueError("Expected seven arm angles and measured gripper opening")
    return value


def nearest_start(start, reference):
    a=arm_vector(start)
    distances=[(float(np.sqrt(np.mean((arm_vector(x)[:7]-a[:7])**2))),name,x) for name,x in reference]
    err,name,matched=min(distances,key=lambda r:(r[0],r[1]))
    b=arm_vector(matched)
    return dict(rms_rad=err,max_joint_rad=float(np.abs(b[:7]-a[:7]).max()),
                reference_actor=name,gripper_gap_mm=float(1000*abs(b[7]-a[7])))


def carried_state(current, previous):
    q=arm_vector(current)
    p=arm_vector(previous)
    return dict(max_joint_rad=float(np.abs(q[:7]-p[:7]).max()),gripper_gap_mm=float(1000*abs(q[7]-p[7])))


def trace(folder, row):
    name=row["trace"]
    if Path(name).name!=name:
        raise ValueError("Unexpected trace path")
    return load(folder/name)


def closure(frames):
    first=next((x for x in frames if x["completed_guard_step"] and x["event"]
                and x["command_gripper"]<-.5),None)
    if first is None:
        return None
    tcp=np.asarray(first["measured_tcp_xyz"],dtype=float)
    target=np.asarray(first["target_xyz"],dtype=float)
    if tcp.shape!=(3,) or target.shape!=(3,) or not np.isfinite(np.r_[tcp,target]).all():
        raise ValueError("Invalid pose at first strong closure")
    return dict(step=first["step"],tcp_to_target_origin_mm=float(1000*np.linalg.norm(tcp-target)),
                observed_holding=first["event"]["held"])


def grasp_transition(frames):
    """Keep a closed command, a held flag, and a sustained guard-complete hold separate."""
    result=dict(first_strong_close_step=None,first_held_step=None,observed_held_steps=0,
                maximum_consecutive_clean_held_steps=0,first_confirmed_hold_step=None,
                first_held_withdrawal_step=None,first_unguarded_or_unobserved_step=None)
    streak=0
    for i,f in enumerate(frames,1):
        if f["step"]!=i:
            raise ValueError("Grasp transition requires consecutive measured control steps")
        event=f.get("event")
        if not f["completed_guard_step"] or not event or f["contacts"]:
            result["first_unguarded_or_unobserved_step"]=i
            break
        command=f["command_gripper"]
        if not np.isfinite(command):
            raise ValueError("Gripper transition requires a finite command")
        if command<-.5 and result["first_strong_close_step"] is None:
            result["first_strong_close_step"]=i
        if event["held"]:
            result["observed_held_steps"]+=1
            if result["first_held_step"] is None:
                result["first_held_step"]=i
        clean=event["held"] and not event["target_neighbor_contact"]
        streak=streak+1 if clean else 0
        result["maximum_consecutive_clean_held_steps"]=max(streak,result["maximum_consecutive_clean_held_steps"])
        if streak==WINDOW and result["first_confirmed_hold_step"] is None:
            result["first_confirmed_hold_step"]=i
        if clean and f["phase"]>=2 and result["first_held_withdrawal_step"] is None:
            result["first_held_withdrawal_step"]=i
    return result


def matched_prefix_motion(expert, policy, expert_start, policy_start):
    """Compare motion relative to each actual start, not an assumed common pose."""
    starts=[arm_vector(x)[:7] for x in (expert_start,policy_start)]
    result={}
    for n in (12,60):
        frames=[seq[:n] for seq in (expert,policy)]
        if any(len(part)!=n or any(not f["completed_guard_step"] or f["contacts"] for f in part) for part in frames):
            continue
        a,b=(np.asarray([f["measured_arm"] for f in part],dtype=float) for part in frames)
        if any(x.shape!=(n,7) or not np.isfinite(x).all() for x in (a,b)):
            raise ValueError("Successor prefix lacks finite seven-axis feedback")
        result[n]=dict(measured_absolute_mae_rad=float(np.abs(a-b).mean()),
                       measured_start_relative_mae_rad=float(np.abs((a-starts[0])-(b-starts[1])).mean()))
    return result


def audit(rebuilt, comparison, aligned=None, *, run=None, early=None, late=None, successor=None, pose=None):
    if pose is not None and (late is None or successor is not None):
        raise ValueError("Pose successor audit requires the isolated pose-augmented view")
    p=load(comparison/"protocol.json")
    ckpt=comparison.parent/"fit/latest.pt"
    receipt=load(comparison.parent/"fit/finished.json")
    source=rebuilt/"training_manifest.json"
    capture_digest=digest(rebuilt/"collection/protocol.json")
    manifest=load(source)
    if (p["rebuilt_provenance_sha256"]!=capture_digest or manifest["capture_protocol_sha256"]!=capture_digest
            or p["checkpoint_sha256"]!=receipt["candidate_sha256"] or p["checkpoint_sha256"]!=digest(ckpt)
            or p.get("learned_policy_uses_simulator_planning_geometry") or not p["all_fixed_stock_columns"]):
        raise ValueError("Successor-state evidence does not match the sealed pure rollout")
    training=manifest["examples"]
    view=None
    if aligned is not None:
        from align_depth_grasp_opening import read_aligned
        training,view=read_aligned(rebuilt,training,aligned)
    if p.get("aligned_training_view_sha256")!=view:
        raise ValueError("Missing or different training view")
    if any((early,late,successor,pose,p.get("corrective_training_view_sha256"),p.get("next_row_training_view_sha256"),
            p.get("pose_corrective_view_sha256"))):
        if not all((run,aligned,early)):
            raise ValueError("Corrective successor audit requires the exact train/validation and capture views")
        from depth_grasp_corrective_view import read_pose_view, read_recovery_views
        from train_depth_grasp_rebuilt_dit import split
        _,base,validation=split(run,rebuilt)
        records,_=read_aligned(rebuilt,base,aligned)
        extra,early_sha,late_sha=read_recovery_views(rebuilt,records,validation,early,late)
        suffix,next_sha=[],None
        if successor is not None:
            from capture_depth_grasp_next_rows import read_view
            suffix,next_sha=read_view(rebuilt,successor)
        pose_sha=None
        if pose is not None:
            suffix,pose_sha=read_pose_view(rebuilt,records,validation,pose,records+extra+validation)
        ids=[r["job"]["id"] for r in records+extra+suffix]
        valid_ids=[r["job"]["id"] for r in validation]
        protocol=load(comparison.parent/"fit/protocol.json")
        expected=dict(corrective_training_view_sha256=early_sha,late_corrective_training_view_sha256=late_sha,
                      next_row_training_view_sha256=next_sha,pose_corrective_view_sha256=pose_sha)
        if (any(p.get(k)!=v or protocol.get(k)!=v for k,v in expected.items()) or len(set(ids))!=len(ids)
                or set(ids)&set(valid_ids) or ids!=protocol["training_episode_ids"]
                or valid_ids!=protocol["validation_episode_ids"]
                or protocol["aligned_training_view_sha256"]!=view or protocol["rebuilt_manifest_sha256"]!=digest(source)):
            raise ValueError("Successor support needs the actual isolated checkpoint cohort")
        training=records+extra+suffix
    references=defaultdict(list)
    held_out=set(map(tuple,p["held_out_columns"]))
    for r in training:
        j=r["job"]
        f=Path(r["file"])
        if (j["level"],j["column"]) in held_out or digest(f)!=r["sha256"]:
            raise ValueError("Training reference changed or overlaps held-out columns")
        with np.load(f,allow_pickle=False) as data:
            references[j["row"]].append((j["actor"],arm_vector(data["state"][0])))
    done=load(comparison/"summary.json")
    rows=[]
    for lane,stats in zip(p["lanes"][:len(done)],done,strict=True):
        first=lane[0]
        if any(first[k]!=stats[k] for k in ("level","column","sku")):
            raise ValueError("Completed roster is reordered")
        name=f"level_{first['level']}_column_{first['column']:02d}.json"
        base,learned=(comparison/n for n in ("geometry","learned"))
        g,l=(load(d/name) for d in (base,learned))
        if l["reset_after_start"] or g["reset_after_start"]:
            raise ValueError("Later picks must not be reset")
        for i,b in enumerate(l["rows"][1:],1):
            job=lane[i]
            actor=job["actor"]
            old=l["rows"][i-1]
            if (not old["held_clear"] or not old["retired_after_verified_exit"] or b["actor"]!=actor
                    or b["row"]!=i+1 or not b["initial_fingerprint"]):
                raise ValueError("A later pick did not follow a verified exit for the same column")
            bf=b["initial_fingerprint"]
            first_state=l["rows"][0]["initial_fingerprint"]
            if (not b["from_live_scene"] or set(bf["stock"])!={j["actor"] for j in lane[i:]}
                    or set(first_state["stock"])!={j["actor"] for j in lane}):
                raise ValueError("Successor no longer contains precisely the live remaining stock")
            prior=trace(learned,old)["steps"][-1]
            end=[*prior["measured_arm"],prior["measured_gripper"]]
            current=trace(learned,b)["steps"]
            valid=[t for t in current if t["completed_guard_step"] and t["event"]]
            output=dict(sku=first["sku"],split=stats["split"],row=i+1,held_clear=b["held_clear"],
                   outcome=b.get("error") or b.get("end_reason"),
                   prior_exit_to_next_arm=carried_state(bf["arm"],end),
                   distance_to_nearest_fit_row_start=nearest_start(bf["arm"],references[i+1]),
                   valid_control_steps=len(valid),observed_holding_steps=sum(t["event"]["held"] for t in valid),
                   strong_close_commands=sum(t["command_gripper"]<-.5 for t in valid),
                   grasp_transition=grasp_transition(current),
                   first_strong_close=closure(current),
                   nearest_tcp_to_instance_origin_mm=min((float(1000*np.linalg.norm(
                       np.asarray(t["measured_tcp_xyz"])-t["target_xyz"])) for t in valid),default=None))
            same_actor=[entry for entry in references[i+1] if entry[0]==actor]
            output.update(stock_delta_since_column_start={name:pose_gap(first_state["stock"][name],pose)
                          for name,pose in bf["stock"].items()},
                          nearest_same_instance_training_start=nearest_start(bf["arm"],same_actor) if same_actor else None)
            if i<len(g["rows"]):
                a=g["rows"][i]
                af=a["initial_fingerprint"]
                if a["actor"]!=actor or a["row"]!=i+1 or not af:
                    raise ValueError("Geometry and DiT successor picked different instances")
                if set(af["sensors"])!=set(bf["sensors"]):
                    raise ValueError("Cannot compare different observation channels")
                geometry_trace=trace(base,a)
                expert_frames=geometry_trace["preparation"]+geometry_trace["steps"]
                output.update(target_shift_against_geometry=pose_gap(af["stock"][actor],bf["stock"][actor]),
                     arm_gap_against_geometry=carried_state(bf["arm"],af["arm"]),
                     differing_sensor_hashes=sorted(k for k,v in bf["sensors"].items() if v!=af["sensors"][k]),
                     geometry_distance_to_nearest_fit_row_start=nearest_start(af["arm"],references[i+1]),
                     geometry_first_strong_close=closure(expert_frames),
                     geometry_grasp_transition=grasp_transition(geometry_trace["steps"]),
                     motion_after_own_start=matched_prefix_motion(expert_frames,current,af["arm"],bf["arm"]))
            rows.append(output)
    return dict(columns_received=len(done),checkpoint=p["checkpoint_sha256"],fit_row_counts={i:len(x) for i,x in references.items()},
                successor_rows=rows,training_support_metric_is_observational=True,queries_executed=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("rebuilt","comparison"):
        p.add_argument(f"--{arg}",type=Path,required=True)
    for arg in ("aligned","run","early","late","successor","pose"):
        p.add_argument(f"--{arg}",type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
