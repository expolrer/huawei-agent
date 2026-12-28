"""Require an exact pixel match to the original Qwen input, not just a replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--item",choices=["nivea","stars","nestle","slam"])
    a=p.parse_args()
    indexes={}
    paths=[a.root/a.item/"boxes.jsonl"] if a.item else sorted(a.root.glob("*/boxes.jsonl"))
    for result_file in paths:
        rows=[json.loads(l) for l in result_file.read_text().splitlines()]
        for row in rows:
            if row["status"]!="scored":
                continue
            images=Path(row["source_log"]).parent/"planner_images"
            if images not in indexes:
                indexes[images]={}
                for path in images.glob("*bounding_box_prediction_current_head_image.png"):
                    digest=hashlib.sha256(np.asarray(Image.open(path).convert("RGB")).tobytes()).hexdigest()
                    indexes[images].setdefault(digest,[]).append(str(path))
            with np.load(result_file.parent/f"seed_{row['seed']:06d}_initial.npz") as data:
                digest=hashlib.sha256(data["rgb"].tobytes()).hexdigest()
            matched=indexes[images].get(digest,[])
            row.update(original_input_sha256=digest,original_input_exact_matches=matched,
                       setup_match_warning=not bool(matched))
        temporary=result_file.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(r)+"\n" for r in rows))
        temporary.replace(result_file)
        reliable=[r for r in rows if r["status"]=="scored" and not r["setup_match_warning"]]
        summary={"item":result_file.parent.name,"episodes":len(rows),"exact_image_matched":len(reliable),
                 "missing_or_ambiguous_box":sum(r["status"]=="no_unique_recorded_box" for r in rows),
                 "sku_iou_ge_05":sum(r["valid_sku_box"] for r in reliable),
                 "selected_iou_ge_05":sum(r["valid_selected_box"] for r in reliable),
                 "sku_zero_intersection":sum(not r["best_sku"] or r["best_sku"]["coverage"]==0 for r in reliable),
                 "selected_zero_intersection":sum(r["selected"]["coverage"]==0 for r in reliable)}
        (result_file.parent/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
