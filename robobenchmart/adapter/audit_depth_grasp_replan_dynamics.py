"""Audit handoff spikes at replans and first-pick failure stages in the live journal."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_depth_grasp_rollout_comparison import audit
from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_target_anchor import load
from verify_depth_grasp_lane_evidence import rotation_deg


def stats_at_boundary(frames, start, hz=20):
    q=np.asarray([start]+[f["command_arm"] for f in frames],dtype=float)
    if q.shape!=(len(frames)+1,7) or not np.isfinite(q).all():
        raise ValueError("Invalid archived arm trajectory")
    v=np.diff(q,axis=0)*hz
    acceleration=np.abs(np.diff(np.vstack([np.zeros((1,7)),v]),axis=0)*hz).max(axis=1)
    logged=np.asarray([f["max_command_acceleration"] for f in frames])
    if not np.allclose(acceleration,logged,atol=2e-4,rtol=1e-6):
        raise ValueError("Logged acceleration disagrees with physical commands")
    index=np.arange(len(frames))
    boundary=(index>0)&(index%EXECUTION_CHUNK==0)
    rest=(index>0)&~boundary
    return dict(startup=acceleration[:1].tolist(),replan=acceleration[boundary].tolist(),interior=acceleration[rest].tolist())


def paired_tracking_terms(reference, candidate):
    """Split the observed joint gap into command gap and differential tracking."""
    horizon = len(reference)
    if not horizon or len(candidate) != horizon:
        raise ValueError("Expected nonempty, equal control windows")
    frames = (reference, candidate)
    for trace in frames:
        if ([f["step"] for f in trace] != list(range(1, horizon + 1))
                or not all(f["completed_guard_step"] for f in trace)):
            raise ValueError("Tracking comparison needs contiguous guard-complete steps")
    arrays = np.asarray([[[f[key] for f in trace] for key in ("command_arm", "measured_arm")]
                         for trace in frames], dtype=float)
    if arrays.shape != (2, 2, horizon, 7) or not np.isfinite(arrays).all():
        raise ValueError("Expected finite seven-axis command and feedback")
    (ref_command, ref_measured), (model_command, model_measured) = arrays
    ref_tracking = ref_measured - ref_command
    model_tracking = model_measured - model_command
    command_gap = model_command - ref_command
    measured_gap = model_measured - ref_measured
    differential = model_tracking - ref_tracking
    terms = dict(command_gap=command_gap, measured_gap=measured_gap, differential_tracking=differential,
                 reference_tracking=ref_tracking, candidate_tracking=model_tracking)
    return dict(square_rad2={name: float(np.square(x).mean()) for name, x in terms.items()},
                cross_rad2=float(2 * np.mean(command_gap * differential)))


def hold_evidence(trace):
    first_stable = last = None
    streak = longest = total = 0
    for step, frame in enumerate(trace["steps"] if trace is not None else (), 1):
        event = frame.get("event") if frame["completed_guard_step"] else None
        if not event or not event["held"]:
            streak = 0
            continue
        total += 1
        streak += 1
        longest = max(longest, streak)
        last = step
        if first_stable is None and streak == 6:
            first_stable = step - 5
    return dict(held_steps=total, longest_held_streak=longest,
                first_stable_hold_start=first_stable, last_held_step=last)


def stopping_stage(row, trace):
    if row is None:
        return "before_first_pick"
    if row["held_clear"]:
        return "first_held_exit_verified"
    if "Future row disturbed" in (row.get("error") or ""):
        return "rear_stock_guard"
    held = hold_evidence(trace)
    if held["first_stable_hold_start"] is not None:
        return "stable_hold_without_verified_exit"
    if held["held_steps"]:
        return "brief_hold_only"
    max_impulse=(trace.get("stock_contacts") or {}).get("max_robot_stock_impulse_ns")
    if max_impulse is None:
        return "no_hold_contact_unknown"
    return "no_hold_with_stock_contact" if max_impulse>0 else "no_hold_or_robot_stock_contact"


def terminal_outcome(row,trial):
    error=(row or {}).get("error") or trial.get("error") or ""
    if "Base rotation exceeded" in error or "base or lift drifted" in error:
        return "fixed_station_guard"
    if "Future row disturbed" in error:
        return "rear_stock_guard"
    if row is None:
        return "setup_rejected"
    if row["held_clear"]:
        return "first_held_exit_verified"
    return row.get("end_reason") or "incomplete"


def station_motion_order(geometry, learned, arrival):
    """Compare deviations against the actual arrival quaternion, not the first tick."""
    if not geometry or not learned or len(arrival)!=4:
        raise ValueError("Expected both measured paths and the saved arrival quaternion")
    steps=len(learned)
    if any([f["step"] for f in frames]!=list(range(1,len(frames)+1)) for frames in (geometry,learned)):
        raise ValueError("Motion order needs full contiguous control-step journals")
    rotation=np.array([rotation_deg(f["base_quat"],arrival) for f in learned],dtype=float)
    h=min(len(geometry),steps)
    reference,commands=[np.array([f["command_arm"] for f in frames[:h]],dtype=float)
                        for frames in (geometry,learned)]
    if reference.shape!=(h,7) or commands.shape!=reference.shape or not np.isfinite([reference,commands]).all():
        raise ValueError("Expected paired finite seven-axis commands")
    gap=np.abs(commands-reference)
    axes=gap.max(axis=1)
    streak=6
    first=next((i for i in range(h-streak+1) if np.all(axes[i:i+streak]>.05)),None)
    def crossing(threshold):
        return next((i+1 for i,value in enumerate(rotation) if value>threshold),None)
    return dict(shared_steps=h,first_sustained_command_gap_step=None if first is None else first+1,
                maximum_axis_gap_at_onset=None if first is None else float(axes[first]),
                rotation_at_onset_deg=None if first is None else float(rotation[first]),
                diagnostic_gap_rad=.05,diagnostic_consecutive_steps=streak,
                first_over_quarter_degree=crossing(.25),first_over_one_degree=crossing(1.),
                maximum_rotation_deg=float(rotation.max()),final_rotation_deg=float(rotation[-1]),
                paired_command_mae_rad={str(n):float(gap[:n].mean()) for n in (12,60) if h>=n})


def fixed_station_audit(root, *, fit=None):
    root=Path(root)
    bound=audit(root,fit=fit)
    protocol=load(root/"protocol.json")
    decisions=[]
    for lane in protocol["lanes"][:bound["counts"].get("completed",0)]:
        j=lane[0]
        name=f"level_{j['level']}_column_{j['column']:02d}.json"
        folders=[root/m for m in ("geometry","learned")]
        expected,live=(load(folder/name) for folder in folders)
        if len(live["rows"])!=1 or "Base rotation exceeded" not in (live["rows"][0].get("error") or ""):
            continue
        result=dict(sku=j["sku"],level=j["level"],column=j["column"],row=1)
        decisions.append(result)
        if live["reset_after_start"] or expected["reset_after_start"] or not expected["rows"]:
            result["status"]="not_comparable"
            continue
        a,b=expected["rows"][0],live["rows"][0]
        if (a["actor"]!=j["actor"] or b["actor"]!=j["actor"] or not a["held_clear"]
                or a["initial_fingerprint"] is None or a["initial_fingerprint"]!=b["initial_fingerprint"]):
            result["status"]="not_comparable"
            continue
        arrival=live["initial_fixed_body"]
        if len(arrival)<7 or rotation_deg(arrival[-4:],b["initial_fingerprint"]["body"][-4:])>1e-5:
            raise ValueError("Cannot relate initial stock and arrival pose to the guard")
        traces=[load(folder/r["trace"]) for folder,r in zip(folders,(a,b),strict=True)]
        if any(t["preparation"] or t.get("between_pick_transition") for t in traces):
            raise ValueError("Unexpected non-policy actions before the first-pick trace")
        order=station_motion_order(*(t["steps"] for t in traces),arrival[-4:])
        if order["first_over_one_degree"]!=len(traces[-1]["steps"]):
            raise ValueError("Recomputed terminal guard does not match the physical journal")
        contacts=traces[-1].get("stock_contacts") or {}
        result.update(order,status="matched_start",
                      maximum_robot_stock_impulse_ns=contacts.get("max_robot_stock_impulse_ns"),
                      maximum_robot_fixture_impulse_ns=contacts.get("max_robot_fixture_impulse_ns"))
    return dict(columns=bound["counts"].get("completed",0),terminal=bound["terminal"],cases=decisions,
                interpretation="Temporal order only; cannot identify the cause of later base rotation",
                simulator_actions_executed=0)


def experiment(root):
    allowed=audit(root)
    n=allowed["counts"].get("completed",0)
    protocol=load(root/"protocol.json")
    failures=Counter()
    outcomes=Counter()
    lanes=[]
    totals={int(h):{role:{k:[] for k in ("startup","replan","interior")} for role in ("geometry","learned")} for h in (12,60)}
    tracking={h:{"all":[],"held_exit_reference":[]} for h in totals}
    eligible=Counter()
    for lane in protocol["lanes"][:n]:
        key=lane[0]
        name=f"level_{key['level']}_column_{key['column']:02d}.json"
        refs=[]
        for role in ("geometry","learned"):
            folder=root/role
            trial=load(folder/name)
            row=trial["rows"][0] if trial["rows"] else None
            data=load(folder/row["trace"]) if row is not None else None
            if role=="learned":
                stage=stopping_stage(row,data)
                terminal=terminal_outcome(row,trial)
                failures[stage]+=1
                outcomes[terminal]+=1
                lanes.append(dict(sku=key["sku"],stage=stage,terminal=terminal,hold=hold_evidence(data),
                    first_steps=row.get("steps") if row else 0,first_error=row.get("error") if row else trial.get("error")))
            refs.append((row,data))
        if any(row is None for row,data in refs):
            continue
        a,b=(r[0]["initial_fingerprint"] for r in refs)
        if a is None or a!=b:
            continue
        if any(d["preparation"] or d.get("between_pick_transition") for _,d in refs):
            raise ValueError("A first-pick diagnostic was given a changed preparation protocol")
        for h, sums in totals.items():
            frames=[data["steps"][:h] for _,data in refs]
            if any(len(x)!=h or not all(f["completed_guard_step"] for f in x) for x in frames):
                continue
            eligible[h]+=1
            pair=paired_tracking_terms(*frames)
            tracking[h]["all"].append(pair)
            if refs[0][0]["held_clear"]:
                tracking[h]["held_exit_reference"].append(pair)
            for (role, vals), tr in zip(sums.items(),frames,strict=True):
                for where,measure in stats_at_boundary(tr,a["arm"][:7]).items():
                    vals[where].extend(measure)
    out={}
    for h,sums in totals.items():
        out[h]=dict(eligible_pairs=eligible[h],roles={role:{group:dict(ticks=len(x), above_demo_acceleration=
            sum(v>2.5005 for v in x),median=float(np.median(x)) if x else None,peak=max(x,default=None))
            for group,x in v.items()} for role,v in sums.items()})
    tracking_summary={h:{label:dict(pairs=len(pairs), rms_rad={name:float(np.sqrt(np.mean(
        [p["square_rad2"][name] for p in pairs]))) for name in pairs[0]["square_rad2"]},
        cross_rad2=float(np.mean([p["cross_rad2"] for p in pairs]))) if pairs else dict(pairs=0)
        for label,pairs in groups.items()} for h,groups in tracking.items()}
    return dict(checkpoint_sha256=allowed["checked_weight_sha256"],finished_columns=n,stopping_stages=dict(failures),
                terminal_outcomes=dict(outcomes),dynamics=out,tracking=tracking_summary,columns=lanes,
                executed_new_commands=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparison",type=Path,required=True)
    p.add_argument("--fixed-station",action="store_true")
    p.add_argument("--fit",type=Path,help="Sealed original fit for a copied comparison")
    args=p.parse_args()
    if args.fit is not None and not args.fixed_station:
        p.error("--fit is only supported in --fixed-station mode")
    result=fixed_station_audit(args.comparison,fit=args.fit) if args.fixed_station else experiment(args.comparison)
    print(json.dumps(result,indent=2))
