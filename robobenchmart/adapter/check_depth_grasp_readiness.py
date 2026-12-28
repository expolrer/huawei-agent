"""Audit paired simulator diagnostics before starting the 540-case evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np

from depth_grasp_base_hold import BASE_HOLD
from evaluate_depth_grasp_dit import BASE_HOLD_PROTOCOL


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(baseline, position_hold):
    def indexed(rows):
        expected = {(level, group, mode)
                    for level in (2, 3, 4)
                    for group, modes in (("matched", ("idle", "expert", "epoch15", "epoch125")),
                                         ("nominal", ("idle", "epoch15", "epoch125")))
                    for mode in modes}
        pairs = {(r["level"], r["group"], r["mode"]): r for r in rows}
        if len(rows) != len(expected) or set(pairs) != expected:
            raise ValueError("Expected exactly 21 unique, completed diagnostic cases")
        return pairs

    old, fixed = indexed(baseline), indexed(position_hold)
    policy_base_max = 0.
    policy_lift_max = 0.
    for key, result in fixed.items():
        before = old[key]
        if result["sku"] != before["sku"] or not np.allclose(
                result["realized_base_in_shelf"], before["realized_base_in_shelf"], atol=1e-6, rtol=0
        ) or abs(result["realized_initial_lift_m"] - before["realized_initial_lift_m"]) > 1e-6:
            raise ValueError(f"Diagnostic starting pose changed for {key}")
        drive_target = np.asarray(result["base_hold_joint_target"])
        if drive_target.shape != (3,) or not np.all(np.isfinite(drive_target)):
            raise ValueError(f"Missing or invalid base drive target for {key}")
        base, lift = result["max_base_drift_m"], result["max_lift_drift_m"]
        if not (0 <= base <= .012 and 0 <= lift <= .006) or result["steps"] <= 0:
            raise ValueError(f"Position-hold drift or execution gate failed for {key}")
        mode = key[2]
        if mode in ("expert", "idle"):
            if (before["error"] or result["error"] or result["steps"] != before["steps"] or
                    (mode == "expert" and not all(r["held_clear"] for r in (before, result)))):
                raise ValueError(f"Stationary/expert control failed for {key}")
        elif (result["end_reason"] not in ("timeout", "held_clear", "guard_rejected") or
              (result["error"] and not (result["forbidden_contacts"] or result["ever_lost_after_grasp"]))):
            raise ValueError(f"Unexpected policy stop for {key}: {result['error']}")
        else:
            policy_base_max = max(policy_base_max, base)
            policy_lift_max = max(policy_lift_max, lift)
    return dict(cases=len(fixed),expert_held_clear=3,policy_cases=12,
                max_policy_base_drift_m=policy_base_max,max_policy_lift_drift_m=policy_lift_max)


def verify(run):
    diagnostics=run/"evaluations"
    base=diagnostics/"drift_diagnostics_v02/data"
    held=diagnostics/"drift_diagnostics_base_hold_v01/data"
    if any(load(path/"finished.json")!={"rows":21} for path in (base,held)):
        raise ValueError("Diagnostics have not finished")
    if load(held/"intervention.json")!=BASE_HOLD:
        raise ValueError("The evaluated base hold differs from the proposed protocol")
    previous=load(run/"eval_deployment_v05/config/eval_manifest.json")
    current=load(run/"eval_deployment_v07/config/eval_manifest.json")
    control=current["control"].copy()
    if (len(current["jobs"])!=540 or current["jobs"]!=previous["jobs"] or
            current["protocol"]!=BASE_HOLD_PROTOCOL or control.pop("base_hold")!=BASE_HOLD or
            control!=previous["control"]):
        raise ValueError("Full evaluation cases or grading controls changed")
    return compare(load(base/"summary.json"),load(held/"summary.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(verify(args.run)))
