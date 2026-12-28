"""Fail closed before formal evaluation; catalog exemplars never count as probes."""
import argparse
import json
from pathlib import Path

from grounding_v3 import PRODUCTS, VERSION


def summarize(rows, minimum=10, required_rate=0.8):
    latest = {(row["item"],row["seed"]):row for row in rows}
    report = {}
    for item in PRODUCTS:
        tests = [row for (key,_),row in latest.items() if key==item and not row.get("catalog_reference",True)]
        selected_correct = sum(row.get("version")==VERSION and row.get("status")=="box_returned"
                      and (row.get("selected",{}).get("coverage") or 0)>=0.7
                      and (row.get("sam_selected",{}).get("iou") or 0)>=0.5 for row in tests)
        # The environment accepts any required-SKU instance; the setup anchor is diagnostic.
        correct = sum(row.get("version")==VERSION and row.get("status")=="box_returned"
                      and (row.get("best_sku",{}).get("iou") or 0)>=0.5
                      and (row.get("best_sku",{}).get("coverage") or 0)>=0.7
                      and (row.get("sam_best_sku",{}).get("iou") or 0)>=0.5 for row in tests)
        report[item] = {"probes":len(tests),"correct_task_sku_instance":correct,
                        "correct_selected_setup_instance":selected_correct,
                        "accepted":len(tests)>=minimum and correct/len(tests)>=required_rate}
    return {"version":VERSION,"minimum_per_item":minimum,"required_rate":required_rate,
            "accepted":all(row["accepted"] for row in report.values()),"items":report}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--minimum",type=int,default=10)
    parser.add_argument("--required-rate",type=float,default=0.8)
    args=parser.parse_args()
    if args.minimum<1 or not 0<args.required_rate<=1:
        parser.error("Invalid readiness thresholds")
    rows=[json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    report=summarize(rows,args.minimum,args.required_rate)
    print(json.dumps(report,indent=2),flush=True)
    if not report["accepted"]:
        raise SystemExit("Grounding v3 has not passed independent task-SKU instance checks")
