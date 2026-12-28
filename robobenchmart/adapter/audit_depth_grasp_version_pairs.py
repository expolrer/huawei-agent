"""Compare model interventions only on identical physical starts and references."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from audit_depth_grasp_rollout_comparison import PREFIXES, audit, compare_pick
from depth_grasp_return_pairing import read_first_retirement
from depth_grasp_target_anchor import load


LOCKED_FIELDS = ("lanes","held_out_columns","trained_columns","rebuilt_provenance_sha256",
                 "all_fixed_stock_columns","uses_simulator_target_masks","paired_prefix_length",
                 "maximum_future_translation_m","maximum_future_rotation_deg","maximum_base_rotation_deg")


def paired_commands(old_trial, new_trial, step_prefixes=PREFIXES):
    """Positive new-minus-old means greater deviation from the same reference."""
    (g0,tg0),(l0,tl0)=old_trial
    (g1,tg1),(l1,tl1)=new_trial
    if any((x["actor"],x["row"])!=(g0["actor"],g0["row"]) for x in (g1,l0,l1)):
        raise ValueError("Versions did not pick the same physical object and row")
    a=g0["initial_fingerprint"]
    if a is None or any(x["initial_fingerprint"]!=a for x in (g1,l0,l1)):
        return dict(status="different_start",prefixes={})
    p0=compare_pick(g0,l0,tg0,tl0)
    p1=compare_pick(g1,l1,tg1,tl1)
    ref0=tg0["preparation"]+tg0["steps"]
    ref1=tg1["preparation"]+tg1["steps"]
    result=dict(status="matched_start",prefixes={},reference_mismatch=[])
    for n in step_prefixes:
        if n not in p0["prefixes"] or n not in p1["prefixes"]:
            continue
        if ref0[:n]!=ref1[:n]:
            result["reference_mismatch"].append(n)
            continue
        result["prefixes"][n]={k:[v,p1["prefixes"][n][k]] for k,v in p0["prefixes"][n].items()}
    if 1 in result["prefixes"]:
        result["first_command_arm_motion_rad"] = [p["first_command_arm_motion_rad"]["learned"] for p in (p0,p1)]
    return result


def geometry_failure(trial):
    if trial["completed_without_prior_row_disturbance"]:
        return "full_pass"
    if not trial["rows"]:
        return "unsettled_before_first_pick" if "did not settle" in str(trial.get("error")) else "setup_other"
    row=trial["rows"][-1]
    error=str(row.get("error") or "")
    detail=row.get("plan_audit") or {}
    tries=detail.get("geometry_plans",[])+detail.get("high_entry_plans",[])
    if "Future row disturbed" in error:
        return "pending_stock_disturbance"
    if "not a shallow support contact" in error:
        return "exit_support_contact_rejected"
    if "unexpected physical contact" in error:
        return "physical_contact_rejected"
    if "No feasible approach" in error and tries:
        if all(not p["accepted"] and "IK at grasp endpoint:" in p["error"] for p in tries):
            return "all_tested_grasp_endpoint_ik_failed"
        return "failed_approach_mixed_reasons"
    if "exit clearance or final hold" in error:
        return "end_hold_or_clearance_not_verified"
    return "other_failure"


def compare_first_retirement(old, new, lane, limits):
    """Keep first-pick capability separate from strict, uninterrupted three-pick success."""
    trials=[trial for _,trial in (old,new)]
    if any(t["reset_after_start"] for t in trials):
        raise ValueError("First-retirement comparison cannot reuse a reset rollout")
    if any(not t["rows"] for t in trials):
        return "setup_unavailable"
    a,b=[t["rows"][0] for t in trials]
    if any((r["row"],r["actor"])!=(1,lane[0]["actor"]) for r in (a,b)):
        raise ValueError("First-retirement comparison changed the intended instance")
    if a["initial_fingerprint"] is None or a["initial_fingerprint"]!=b["initial_fingerprint"]:
        return "different_start"
    before,after=(read_first_retirement(folder,trial,lane,limits) is not None
                  for folder,trial in (old,new))
    return {(True,True):"preserved",(True,False):"lost",(False,True):"gained",(False,False):"neither"}[before,after]


def version_pairs(old,new, *, old_fit=None):
    proto0,proto1=(load(p/"protocol.json") for p in (old,new))
    if (any(proto0[k]!=proto1[k] for k in LOCKED_FIELDS)
            or any(p["learned_policy_uses_simulator_planning_geometry"] for p in (proto0,proto1))):
        raise ValueError("Versions must use the same fixed-scene pure-policy protocol")
    baseline,candidate=audit(old,fit=old_fit),audit(new)
    n=min(baseline["counts"].get("completed",0),candidate["counts"].get("completed",0))
    out=[]
    aggregate=defaultdict(list)
    expert_failures=Counter()
    for i,lane in enumerate(proto0["lanes"]):
        k=lane[0]
        name=f"level_{k['level']}_column_{k['column']:02d}.json"
        if i<baseline["counts"].get("completed",0):
            expert_failures[geometry_failure(load(old/"geometry"/name))]+=1
        if i>=n:
            continue
        pair=[]
        learned=[]
        for root in (old,new):
            pick_rows=[]
            for role in ("geometry","learned"):
                folder=root/role
                trial=load(folder/name)
                if trial["reset_after_start"]:
                    raise ValueError("A paired rollout reset after start")
                if role=="learned":
                    learned.append((folder,trial))
                if not trial["rows"]:
                    continue
                first=trial["rows"][0]
                pick_rows.append((first,load(folder/first["trace"])))
            pair.append(pick_rows)
        row=dict(sku=k["sku"],level=k["level"],column=k["column"],status="setup_unavailable",prefixes={},
                 first_retirement=compare_first_retirement(*learned,lane,proto0))
        if all(len(x)==2 for x in pair):
            row.update(paired_commands(*pair))
        for h,scores in row["prefixes"].items():
            aggregate[h].append(scores)
        out.append(row)
    return dict(overlap=n,baseline_terminal=baseline["terminal"],candidate_terminal=candidate["terminal"],
                paired_setup_counts=dict(Counter(x["status"] for x in out)),
                first_retirement_transitions=dict(Counter(x["first_retirement"] for x in out)),
                baseline_geometry_outcomes=dict(expert_failures),
                paired_first_pick_prefixes={h:dict(count=len(v),means={k:
                    [math.fsum(x[k][j] for x in v)/len(v) for j in (0,1)] for k in v[0]}) for h,v in sorted(aggregate.items())},
                baseline_checkpoint=baseline["checked_weight_sha256"],candidate_checkpoint=candidate["checked_weight_sha256"],
                pairs=out)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old",type=Path,required=True)
    p.add_argument("--new",type=Path,required=True)
    print(json.dumps(version_pairs(**vars(p.parse_args())),indent=2))
