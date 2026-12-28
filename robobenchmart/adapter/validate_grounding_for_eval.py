"""Block expensive formal automatic-mask evaluation if grounding is unvalidated."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,required=True)
    args=parser.parse_args()
    latest={}
    for line in args.results.read_text().splitlines():
        row=json.loads(line)
        latest[(row["item"],row["seed"])]=row
    summary={}
    for item in ["nivea","stars","nestle","slam"]:
        rows=[row for (product,_),row in latest.items() if product==item]
        correct=sum(row.get("status")=="box_returned"
                    and (row.get("sku",{}).get("iou") or 0)>=0.4
                    and (row.get("sku",{}).get("recall") or 0)>=0.7 for row in rows)
        summary[item]={"probes":len(rows),"correct":correct,
                       "accepted":len(rows)>=10 and correct/len(rows)>=0.8}
    print(json.dumps(summary,indent=2),flush=True)
    if not all(v["accepted"] for v in summary.values()):
        raise SystemExit("Grounding is not validated. Formal auto evaluation is blocked; do not substitute oracle masks.")


if __name__=="__main__":
    main()
