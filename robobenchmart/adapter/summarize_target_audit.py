"""Summarize initial-box and initial-Cutie diagnostics without conflating instances."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from target_audit_metrics import mask_metrics,best_instance_metrics


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    result={"scope":"all recorded initial boxes and replayed initial SAM/Cutie masks; not full temporal tracking",
            "items":{}}
    for folder in sorted(a.root.iterdir()):
        summary=folder/"summary.json"
        if not summary.exists():continue
        entry=json.loads(summary.read_text())
        masks=[]
        errors=[]
        mask_file=folder/"initial_masks.jsonl"
        if mask_file.exists():
            errors=[json.loads(l) for l in mask_file.read_text().splitlines() if json.loads(l)["status"]!="scored"]
        box_rows=[json.loads(l) for l in (folder/"boxes.jsonl").read_text().splitlines()]
        original_areas={}
        for log in {r["source_log"] for r in box_rows if r["status"]=="scored"}:
            for line in Path(log).read_text().splitlines():
                event=json.loads(line)
                if event["event"]=="sam_cutie_initialized":
                    original_areas[event["episode_seed"]]=(event["sam_area"],event["tracked_area"])
        replayed=[json.loads(l) for l in mask_file.read_text().splitlines()] if mask_file.exists() else []
        area_matches=sum(r.get("status")=="scored" and original_areas.get(r["seed"])==
                         (r["sam_selected"]["pred_area"],r["cutie_selected"]["pred_area"]) for r in replayed)
        for path in sorted(folder.glob("seed_*_initial_mask.png")):
            seed=int(path.name.split("_")[1])
            pred=np.asarray(Image.open(path))>0
            with np.load(folder/f"seed_{seed:06d}_initial.npz") as data:
                selected=mask_metrics(pred,data["segmentation"]==int(data["selected_id"]))
                best=best_instance_metrics(pred,data["segmentation"],data["sku_ids"])
            masks.append({"seed":seed,"selected":selected,"best_sku_instance":best})
        entry.update(initial_masks_scored=len(masks),mask_initialization_errors=len(errors),
                     replayed_initial_mask_area_matches_original=area_matches,
                     preposition_failures=sum(r["original_result"]["status"]=="preposition_failed" for r in box_rows),
                     initial_mask_selected_iou_ge_05=sum((r["selected"]["iou"] or 0)>=.5 for r in masks),
                     initial_mask_best_sku_iou_ge_05=sum((r["best_sku_instance"]["iou"] or 0)>=.5 for r in masks),
                     initial_mask_selected_no_overlap=sum(r["selected"]["iou"]==0 for r in masks),
                     initial_mask_best_sku_no_overlap=sum(r["best_sku_instance"]["iou"]==0 for r in masks))
        (folder/"initial_mask_instance_metrics.json").write_text(json.dumps(masks,indent=2)+"\n")
        result["items"][folder.name]=entry
    (a.root/"audit_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
