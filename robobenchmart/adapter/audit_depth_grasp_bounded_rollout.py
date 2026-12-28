"""Independently read a same-weight bounded-arm intervention without scoring it as pure DiT."""

import argparse
from collections import Counter
import json
from pathlib import Path

from audit_depth_grasp_rollout_comparison import audit as audit_baseline
from audit_depth_grasp_row_progress import failure_stage
from audit_depth_grasp_version_pairs import LOCKED_FIELDS, paired_commands
from depth_grasp_command_dynamics import ARM_DYNAMICS, paired_motion
from depth_grasp_target_anchor import digest, load
from verify_depth_grasp_lane_evidence import inspect_held_prefix, verify_pass


def audit(reference, bounded, fit):
    orig=audit_baseline(reference,fit=fit)
    files=("protocol.json","summary.json","finished.json")
    p=load(bounded/files[0])
    q=load(reference/files[0])
    if (not orig["terminal"] or p["protocol"] not in ("paired_arm_dynamics_only_v2","paired_corrective_arm_dynamics_only_v1")
            or p["arm_command_intervention"]!=ARM_DYNAMICS
            or any(p[k]!=q[k] for k in (*LOCKED_FIELDS,"checkpoint_sha256","aligned_training_view_sha256","dit_action_encoding"))
            or p.get("corrective_training_view_sha256")!=q.get("corrective_training_view_sha256")
            or p["no_return_reference_sha256"]!={f:digest(reference/f) for f in files}
            or p["learned_policy_uses_simulator_planning_geometry"] or p["can_only_intervene_after_verified_retirement"]):
        raise ValueError("Bounded rollout does not preserve the sealed same-weight reference")
    summaries=load(bounded/files[1]) if (bounded/files[1]).is_file() else []
    past=load(reference/files[1])
    rows=[]
    baseline_stats,candidate_stats=Counter(),Counter()
    for lane,summary,original in zip(p["lanes"][:len(summaries)],summaries,past[:len(summaries)],strict=True):
        job=lane[0]
        if any(summary[k]!=job[k] or original[k]!=job[k] for k in ("level","column","sku")) or summary["split"]!=original["split"]:
            raise ValueError("Bounded rollout changed the fixed roster or partition")
        leaf=f"level_{job['level']}_column_{job['column']:02d}.json"
        g=reference/"geometry"
        a,b=reference/"learned",bounded/"bounded_arm"
        ta,tb=(load(d/leaf) for d in (a,b))
        motion=paired_motion(ta,tb,a,b,20)
        if (any(summary[k]!=v for k,v in motion.items()) or
                bool(tb["completed_without_prior_row_disturbance"] and not tb.get("independent_rejection"))!=summary["bounded_full_pass"]
                or original["learned_full_pass"]!=summary["original_full_pass"]):
            raise ValueError("Stored bounded result does not match its physical traces")
        if summary["bounded_full_pass"]:
            verify_pass(b,lane,tb,p)
        evidence=dict(sku=job["sku"],split=summary["split"],same_start=motion["same_first_start"],
                      bounded_rows=motion["arm_dynamics_bound_verified_rows"],prefix_errors={})
        for trial,d,counts,key in ((ta,a,baseline_stats,"baseline"),(tb,b,candidate_stats,"bounded")):
            progress=inspect_held_prefix(d,lane,trial,p)
            reason=failure_stage(trial)
            counts[reason]+=1
            counts["physical_first_exit"]+=progress["physical_held_exits"]>=1
            counts["physical_second_exit"]+=progress["physical_held_exits"]>=2
            counts["strict_first_exit"]+=progress["strict_held_exits"]>=1
            evidence[key]=dict(failure_stage=reason,**progress)
        tg=load(g/leaf)
        if motion["same_first_start"] and tg["rows"]:
            x,y,z=(t["rows"][0] for t in (tg,ta,tb))
            if any(Path(r["trace"]).name!=r["trace"] for r in (x,y,z)):
                raise ValueError("Unexpected trace path")
            expert=(x,load(g/x["trace"]))
            evidence["prefix_errors"]=paired_commands((expert,(y,load(a/y["trace"]))),
                                                       (expert,(z,load(b/z["trace"]))))["prefixes"]
        rows.append(evidence)
    counts=dict(columns=len(rows),same_first_starts=sum(r["same_start"] for r in rows),
                paired_original_passes=sum(s["same_first_start"] and s["original_full_pass"] for s in summaries),
                paired_bounded_passes=sum(s["same_first_start"] and s["bounded_full_pass"] for s in summaries),
                all_bounded_passes=sum(s["bounded_full_pass"] for s in summaries),promoted=False)
    terminal=(bounded/files[2]).is_file()
    if terminal and (len(rows)!=36 or load(bounded/files[2])!=counts):
        raise ValueError("Bounded rollout terminal receipt is inconsistent")
    return dict(terminal=terminal,weight_sha256=orig["checked_weight_sha256"],**counts,
                baseline_outcomes=dict(baseline_stats),bounded_outcomes=dict(candidate_stats),rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","bounded","fit"):
        parser.add_argument("--"+name,type=Path,required=True)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2))
