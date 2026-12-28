"""Report partial physical exits separately from the fixed-roster strict verdict."""

import argparse
from collections import Counter
import json
from pathlib import Path

from audit_depth_grasp_rollout_comparison import audit
from depth_grasp_target_anchor import load
from verify_depth_grasp_lane_evidence import inspect_held_prefix


def failure_stage(record):
    row=record["rows"][-1] if record["rows"] else None
    error=(row or {}).get("error") or record.get("error") or ""
    if "Future row disturbed" in error:
        return "rear_stock_guard"
    if "Base rotation exceeded" in error or "base or lift drifted" in error:
        return "fixed_station_guard"
    if "unexpected physical contact" in error:
        return "forbidden_contact"
    if "lost physical grasp" in error:
        return "lost_hold"
    if row is None:
        return "before_first_pick"
    if row["held_clear"]:
        return "held_exit"
    return row.get("end_reason") or "incomplete"


def progress(root, *, fit=None):
    bound=audit(root,fit=fit)
    p=load(root/"protocol.json")
    folder=root/"learned"
    counts=Counter()
    rows=[]
    for lane in p["lanes"][:bound["counts"].get("completed",0)]:
        job=lane[0]
        trial=load(folder/f"level_{job['level']}_column_{job['column']:02d}.json")
        verified=inspect_held_prefix(folder,lane,trial,p)
        row=dict(sku=job["sku"],level=job["level"],column=job["column"],rows_attempted=len(trial["rows"]),
                 failure_stage=failure_stage(trial),**verified)
        for j in range(1,4):
            if row["rows_attempted"]>=j:
                counts[f"row_{j}_attempted"]+=1
            if row["physical_held_exits"]>=j:
                counts[f"through_row_{j}_physical"]+=1
            if row["strict_held_exits"]>=j:
                counts[f"through_row_{j}_strict"]+=1
        counts["rear_stock_rejections"]+=row["failure_stage"]=="rear_stock_guard"
        rows.append(row)
    return dict(weight=bound["checked_weight_sha256"],terminal=bound["terminal"],rows=rows,
                completed_columns=len(rows),formal_strict_full_passes=bound["counts"].get("learned_full_pass",0),
                partial_counts=dict(counts))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison",type=Path,required=True)
    parser.add_argument("--fit",type=Path,help="Original fit directory for an isolated reevaluation")
    args=parser.parse_args()
    print(json.dumps(progress(args.comparison,fit=args.fit),indent=2))
