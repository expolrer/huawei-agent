"""Relate an archived stationary control to an exact later learned rollout."""

import argparse
from collections import Counter
import json
from pathlib import Path

from depth_grasp_rear_idle_control import cases
from depth_grasp_target_anchor import digest, load


def compare_one(expected_start, required_substeps, archived):
    if type(required_substeps) is not int or required_substeps<=0:
        raise ValueError("Missing the active failure time in physics substeps")
    if archived is None:
        return dict(status="no_archived_control")
    active,idle=archived["active"],archived["idle"]
    if (not archived["comparable"] or active["initial"]!=idle["initial"]
            or idle["initial"]!=archived["expected_initial_fingerprint"] or idle["error"]
            or any(idle["contacts"][k]!=0. for k in ("max_robot_stock_impulse_ns","max_robot_fixture_impulse_ns"))):
        raise ValueError("Archived control did not have a valid stationary comparison")
    if idle["initial"]!=expected_start:
        return dict(status="different_initial_state")
    available=idle["contacts"]["total_substeps"]
    crossing=idle["first_idle_absolute_limit"]
    if (type(available) is not int or available<=0 or (crossing is not None and
            (type(crossing) is not int or not 1<=crossing<=available))):
        raise ValueError("Invalid archived stationary duration")
    if crossing is not None and crossing<=required_substeps:
        status="stationary_crossing_by_failure_time"
    elif available>=required_substeps:
        status="stationary_not_crossed_by_failure_time"
    else:
        status="archived_window_too_short"
    return dict(status=status,archived_idle_substeps=available,first_archived_crossing=crossing)


def audit(comparison, rebuilt, fit, archived):
    p,s,receipt=(load(archived/file) for file in ("protocol.json","summary.json","finished.json"))
    if (p["protocol"]!="paired_stationary_stock_diagnostic_v1" or not p["original_guard_thresholds_preserved"]
            or not p["no_geometry_or_solver_change"] or p["source_protocol_sha256"]!=digest(rebuilt/"collection/protocol.json")
            or p["scope"]!=[x["sku"] for x in s] or not receipt["cases"]==receipt["comparable"]==len(s)):
        raise ValueError("Archived stationary control did not use the exact guarded shelf setup")
    known={x["sku"]:x for x in s}
    if len(known)!=len(s):
        raise ValueError("Duplicate stationary evidence")
    lanes=load(comparison/"protocol.json")["lanes"]
    source=cases(comparison,rebuilt,fit,lanes)
    rows=[]
    for (level,column),case in source["attempted_cases"].items():
        trial=comparison/"learned"/f"level_{level}_column_{column:02d}.json"
        if digest(trial)!=case["trial_sha256"]:
            raise ValueError("Learned trial changed")
        trace=trial.parent/load(trial)["rows"][0]["trace"]
        if digest(trace)!=case["trace_sha256"]:
            raise ValueError("Learned trace changed")
        observed=load(trace)
        n=observed["stock_contacts"]["total_substeps"]
        rows.append(dict(sku=case["sku"],active_guard_step=case["ticks"],active_guard_substeps=n,
                         **compare_one(case["expected_start"],n,known.get(case["sku"]))))
    return dict(learned_source_sha256=source["comparison_protocol_sha256"],archived_summary_sha256=digest(archived/"summary.json"),
                results=rows,counts=dict(Counter(r["status"] for r in rows)),new_physics_executed=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("comparison","rebuilt","fit","archived"):
        parser.add_argument("--"+name,type=Path,required=True)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2))
