"""Compare executed actions on exactly matched starts without hiding early guard stops."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_target_anchor import digest, load
from verify_depth_grasp_lane_evidence import finite, matched_prefix_mae, verify_pass


PREFIXES = (1, EXECUTION_CHUNK, 2 * EXECUTION_CHUNK, 60)


def compare_pick(expert, learner, trace, policy_trace):
    if (expert["row"], expert["actor"]) != (learner["row"], learner["actor"]):
        raise ValueError("Different target in paired comparison")
    a, b = expert["initial_fingerprint"], learner["initial_fingerprint"]
    result = dict(row=expert["row"], actor=expert["actor"], matched_start=a is not None and a == b, prefixes={})
    if not result["matched_start"]:
        return result
    reference = trace["preparation"] + trace["steps"]
    actual = policy_trace["preparation"] + policy_trace["steps"]
    for n in PREFIXES:
        scores = matched_prefix_mae(reference, actual, n)
        if scores is not None:
            result["prefixes"][n] = scores
    if 1 in result["prefixes"]:
        arrival = a["arm"][:7]
        q0, q1 = reference[0]["command_arm"], actual[0]["command_arm"]
        finite([*arrival, *q0, *q1])
        result["first_command_arm_motion_rad"] = {
            k: max(abs(v-w) for v,w in zip(arrival, values, strict=True))
            for k,values in (("geometry",q0),("learned",q1))}
    return result


def audit(root, *, fit=None):
    p = load(root / "protocol.json")
    fit = root.parent / "fit" if fit is None else fit
    checkpoint = fit / "latest.pt"
    trained = load(fit / "finished.json")
    if (not p["all_fixed_stock_columns"] or len(p["lanes"]) != 36
            or len({j["actor"] for lane in p["lanes"] for j in lane}) != 108
            or p["checkpoint_sha256"] != trained["candidate_sha256"] or digest(checkpoint) != trained["candidate_sha256"]):
        raise ValueError("Not a complete-roster, checksum-bound learned rollout")
    summary = root / "summary.json"
    rows = load(summary) if summary.is_file() else []
    counts, errors = Counter(), Counter()
    numbers = defaultdict(list)
    details = []
    for lane, result in zip(p["lanes"][:len(rows)], rows, strict=True):
        key = result["level"], result["column"], result["sku"]
        if tuple(lane[0][k] for k in ("level", "column", "sku")) != key or [j["row"] for j in lane] != [1,2,3]:
            raise ValueError("Evaluation order or roster was changed")
        scene = f"level_{key[0]}_column_{key[1]:02d}.json"
        paths = [root / k for k in ("geometry", "learned")]
        expert, learner = [load(k / scene) for k in paths]
        counts["completed"] += 1
        for label, path, trial in zip(("geometry", "learned"), paths, (expert, learner), strict=True):
            for job, pick in zip(lane, trial["rows"]):
                if (job["row"],job["actor"]) != (pick["row"],pick["actor"]):
                    raise ValueError("Rollout picked an unexpected actor or row")
                if Path(pick["trace"]).name != pick["trace"]:
                    raise ValueError("Invalid trace path")
            passed = result[f"{label}_full_pass"]
            if passed:
                verify_pass(path,lane,trial,p)
                counts[f"{label}_full_pass"] += 1
            elif label == "learned":
                row = trial["rows"][-1] if trial["rows"] else {}
                error = row.get("error") or trial.get("error") or row.get("end_reason") or "incomplete"
                errors[f"row_{row.get('row',0)}: {error.split(':',1)[0]}"] += 1

        comparisons = []
        for ex, le in zip(expert["rows"], learner["rows"]):
            item = compare_pick(ex, le, load(paths[0]/ex["trace"]), load(paths[1]/le["trace"]))
            comparisons.append(item)
            if item["matched_start"]:
                counts["matching_starts"] += 1
            for n,scores in item["prefixes"].items():
                numbers[n].append(scores)
        details.append(dict(sku=key[2], split=result["split"], geometry_pass=result["geometry_full_pass"],
                            learned_pass=result["learned_full_pass"], comparisons=comparisons))
    terminal = (root/"finished.json").is_file()
    if terminal:
        final = load(root/"finished.json")
        if (len(rows) != 36 or final["columns"] != 36 or final["geometry_passes"] != counts["geometry_full_pass"]
                or final["learned_passes"] != counts["learned_full_pass"]):
            raise ValueError("Final receipt disagrees with verified summaries")
    aggregate = {n: dict(count=len(numbers[n]),
                        means={k: math.fsum(x[k] for x in numbers[n])/len(numbers[n]) for k in numbers[n][0]}
                        if numbers[n] else {}) for n in PREFIXES}
    return dict(terminal=terminal,planned=36,counts=dict(counts),prefixes=aggregate,guard_outcomes=dict(errors),
                checked_weight_sha256=p["checkpoint_sha256"],guarded_comparisons=details)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison",type=Path,required=True)
    parser.add_argument("--fit",type=Path,help="Original fit directory for an isolated reevaluation")
    args=parser.parse_args()
    print(json.dumps(audit(args.comparison,fit=args.fit),indent=2))
