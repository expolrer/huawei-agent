"""Compare timing and path error on equal, guard-complete rollout prefixes."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_depth_grasp_approach_timing import project_approach, project_onto_path
from audit_depth_grasp_rollout_comparison import audit as verify_rollout
from audit_depth_grasp_version_pairs import LOCKED_FIELDS
from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_target_anchor import load


def precontact_prefix(steps, *, measure=None):
    commands=[]
    for index,f in enumerate(steps,1):
        if f["step"]!=index:
            raise ValueError("Invalid control-step sequence")
        if (f["phase"]!=0 or not f["completed_guard_step"] or f["contacts"] or not f["event"]
                or f["event"]["held"] or f["event"]["target_neighbor_contact"]):
            break
        commands.append(f["measured_arm"] if measure is None else measure(f))
    return commands


def precontact_progress(expert,frames,horizon):
    """Use all guard-complete approach steps, including traces longer than the demonstration."""
    projected,errors,reference=project_onto_path(expert,frames)
    length=float(reference[-1])
    if length<=1e-5 or not 1<=horizon<len(frames):
        raise ValueError("Progress comparison requires a moving reference and a complete paired prefix")
    fraction=projected/length
    close=errors<=.03
    latest_close=np.flatnonzero(close)
    first_near_target=np.flatnonzero(close&(fraction>=.90))
    best_index=int(np.argmax(fraction))
    outside=None
    for end in range(EXECUTION_CHUNK,len(errors)):
        first=end-EXECUTION_CHUNK+1
        if not close[first:end+1].any():
            outside=dict(start_step=first,confirmed_step=end,projected_progress=float(fraction[first]),
                         path_error_rad=float(errors[first]))
            break
    return dict(available_steps=len(frames)-1,expert_path_length_rad=length,
                paired_step_progress=float(fraction[horizon]),maximum_progress=float(fraction[best_index]),
                maximum_progress_step=best_index,final_progress=float(fraction[-1]),
                maximum_progress_while_near_path=float(fraction[latest_close].max()) if latest_close.size else None,
                first_at_ninety_percent_within_path_band=int(first_near_target[0]) if first_near_target.size else None,
                first_sustained_path_departure=outside,final_path_error_rad=float(errors[-1]),diagnostic_band_rms_rad=.03)


def audit(old,new,*,old_fit=None,horizon=60):
    if horizon not in (12,60):
        raise ValueError("Compare a preregistered 12- or 60-step prefix")
    a,b=verify_rollout(old,fit=old_fit),verify_rollout(new)
    protocols=[load(x/"protocol.json") for x in (old,new)]
    if (any(protocols[0][k]!=protocols[1][k] for k in LOCKED_FIELDS)
            or any(p["learned_policy_uses_simulator_planning_geometry"] for p in protocols)):
        raise ValueError("Both policies must use the same unassisted roster and guards")
    done=min(a["counts"].get("completed",0),b["counts"].get("completed",0))
    cases=[]
    for i,lane in enumerate(protocols[0]["lanes"][:done]):
        j=lane[0]
        leaf=f"level_{j['level']}_column_{j['column']:02d}.json"
        roots=[r/k for r in (old,new) for k in ("geometry","learned")]
        trials=[load(d/leaf) for d in roots]
        item=dict(sku=j["sku"], status="setup_or_reference_missing",
                  split=a["guarded_comparisons"][i]["split"],geometry_reference_full_pass=
                  all(r["guarded_comparisons"][i]["geometry_pass"] for r in (a,b)))
        cases.append(item)
        if not item["geometry_reference_full_pass"] or any(t["reset_after_start"] or not t["rows"] for t in trials):
            continue
        rows=[t["rows"][0] for t in trials]
        start=rows[0]["initial_fingerprint"]
        if (start is None or any(r["initial_fingerprint"]!=start or r["actor"]!=j["actor"] or
                                 r["row"]!=1 for r in rows)):
            item["status"]="different_start"
            continue
        traces=[load(d/r["trace"]) for d,r in zip(roots,rows,strict=True)]
        if any(t["preparation"] or t.get("between_pick_transition") for t in traces):
            raise ValueError("A paired first pick cannot include an intervention")
        ref0,live0,ref1,live1=[precontact_prefix(t["steps"]) for t in traces]
        if ref0!=ref1:
            item["status"]="expert_path_changed"
        elif min(len(x) for x in (ref0,live0,live1))<horizon:
            item["status"]="not_enough_compliant_steps"
        else:
            initial=start["arm"][:7]
            # Include the measured start in both curves without changing the execution boundary indices.
            g=[initial]+ref0
            item.update(status="compared",reference_precontact_steps=len(g)-1)
            for key,frames in (("old",live0),("new",live1)):
                stats=project_approach(ref0,frames[:horizon],replan_chunk=EXECUTION_CHUNK)
                nearest=project_approach(g,[initial]+frames[:horizon])["nearest_path_rms_rad"]
                stats["nearest_path_including_initial_rms_rad"]=nearest
                stats["through_end_precontact"]=precontact_progress(g,[initial]+frames,horizon)
                item[key]=stats
    counted=[c for c in cases if c["status"]=="compared"]
    fields=("same_step_rms_rad","nearest_path_rms_rad","projected_arc_at_last_step_rad","projected_backward_travel_rad")
    return dict(overlap=done,counts=dict(Counter(c["status"] for c in cases)),horizon=horizon,cases=cases,
                matched_means={key:{k:float(np.mean([c[key][k] for c in counted])) for k in fields}
                               for key in ("old","new")} if counted else {},executed_actions=0,new_terminal=b["terminal"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for option in ("old","new","old-fit"):
        p.add_argument("--"+option,type=Path,required=option!="old-fit")
    p.add_argument("--horizon",type=int,default=60,choices=(12,60))
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
