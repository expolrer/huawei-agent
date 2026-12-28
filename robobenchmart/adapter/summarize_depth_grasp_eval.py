"""Summarize the frozen all-slot evaluation without counting setup errors as policy failures."""
import argparse
import json
from pathlib import Path

from depth_grasp_contract import save_json
from evaluate_depth_grasp_dit import BASE_HOLD_PROTOCOL, PROTOCOL, read_completed


def summarize(manifest, results):
    jobs=manifest["jobs"]
    if (manifest["protocol"] not in (PROTOCOL,BASE_HOLD_PROTOCOL) or len(jobs)!=540 or
            len({j["actor"] for j in jobs})!=108 or len({j["sku"] for j in jobs})!=36):
        raise ValueError("Not the frozen 540-case all-slot protocol")
    scores={}
    for job in jobs:
        counts=scores.setdefault(job["sku"],dict(planned=0,completed=0,setup_rejected=0,
            grasped=0,held_clear=0,guard_rejected=0,timeout=0))
        counts["planned"]+=1
    for r in results:
        counts=scores[r["sku"]]
        counts["completed"]+=1
        reason=r["end_reason"]
        grasped,clear=r["reached_grasp"],r["held_clear"]
        if clear!=(reason=="held_clear") or (clear and not grasped) or (reason=="fixture_setup_rejected" and grasped):
            raise ValueError(f"Conflicting terminal result for job {r['job_id']}")
        if reason=="fixture_setup_rejected":
            counts["setup_rejected"]+=1
        else:
            counts["grasped"]+=int(grasped)
            counts["held_clear"]+=int(clear)
            if reason in ("guard_rejected","timeout"):
                counts[reason]+=1
    total={k:sum(v[k] for v in scores.values()) for k in next(iter(scores.values()))}
    for counts in [total,*scores.values()]:
        n=counts["completed"]-counts["setup_rejected"]
        counts["policy_rollouts"]=n
        counts["grasp_rate"]=counts["grasped"]/n if n else None
        counts["held_clear_rate"]=counts["held_clear"]/n if n else None
    return dict(protocol=manifest["protocol"],all_jobs_recorded=len(results)==len(jobs),
                clean_completion=len(results)==len(jobs) and not total["setup_rejected"],
                checkpoint_sha256=manifest.get("checkpoint_sha256"),
                total=total,by_sku=dict(sorted(scores.items())))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("evaluation",type=Path)
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    manifest=json.loads((args.evaluation/"eval_manifest.json").read_text(encoding="utf-8"))
    results_file=args.evaluation/"results.jsonl"
    results=read_completed(results_file,manifest["jobs"])
    report=summarize(manifest,results)
    if args.output:
        save_json(args.output,report)
    print(json.dumps(report,indent=2))
