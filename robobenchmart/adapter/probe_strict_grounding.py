"""Re-ground stored RGB only; simulator labels are used after VLM output for scoring."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

DEX=Path.home()/"robot/dexgraspvla"
sys.path[:0]=[str(DEX),str(DEX/"scripts")]
from planner.dexgraspvla_planner import DexGraspVLAPlanner
from inference_utils.utils import get_image_url
from strict_sku_planner import StrictSkuPlanner
from target_audit_metrics import mask_metrics, best_instance_metrics


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--count",type=int,default=3)
    a=p.parse_args()
    output=a.root/"strict_sku_probes"
    output.mkdir(exist_ok=True)
    names={"nivea":"Nivea Body Milk bottle","stars":"Nestle Honey Stars cereal box",
           "nestle":"Nestle Fitness Chocolate Cereals box","slam":"SLAM luncheon meat can"}
    planner=DexGraspVLAPlanner(base_url="http://127.0.0.1:18001/v1",model_name="Qwen3-VL-4B-Instruct")
    images=output/"images"; images.mkdir(exist_ok=True)
    with (output/"planner.log").open("a") as log, (output/"results.jsonl").open("a") as results:
        planner.set_logging(log,str(images))
        for item,product in names.items():
            for path in sorted((a.root/item).glob("seed_*_initial.npz"))[:a.count]:
                record={"item":item,"seed":int(path.name.split("_")[1]),"protocol":"strict_sku_v2_rgb_only"}
                try:
                    with np.load(path) as data:
                        rgb=data["rgb"]
                        # Segmentation is not part of either planner request.
                        target=data["segmentation"]==int(data["selected_id"])
                        segmentation=data["segmentation"]
                        sku_ids=data["sku_ids"]
                    strict=StrictSkuPlanner(planner,f"Pick up the {product} from the shelf and place it in the basket.")
                    url=get_image_url(rgb)
                    inputs={"images":{"current_head_image":url}}
                    instruction=strict.request_task("grasping_instruction_proposal",inputs)
                    proposal=strict.request_task("bounding_box_prediction",{**inputs,"grasping_instruction":instruction})
                    box=np.asarray(proposal["bbox_2d"],dtype=float)
                    if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box<0) or np.any(box>1000) or np.any(box[2:]<=box[:2]):
                        raise ValueError("Invalid normalized box")
                    h,w=rgb.shape[:2]
                    x1,y1,x2,y2=np.rint(box*np.array([w,h,w,h])/1000).astype(int)
                    boxmask=np.zeros((h,w),bool);boxmask[y1:y2,x1:x2]=True
                    record.update(status="box_returned",instruction=instruction,proposal=proposal,
                                  selected=mask_metrics(boxmask,target),
                                  sku=best_instance_metrics(boxmask,segmentation,sku_ids))
                except Exception as exc:
                    record.update(status="abstained_or_error",error=repr(exc))
                results.write(json.dumps(record)+"\n"); results.flush()
                print(json.dumps(record),flush=True)


if __name__=="__main__":
    main()
