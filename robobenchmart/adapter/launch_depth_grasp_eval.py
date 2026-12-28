"""Resolve the completed 50-demo checkpoint and launch the deployed all-slot evaluator."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch


def resolve_artifacts(run):
    locations=(
        (run/"pipeline_status.json",run/"model/latest.pt",run/"episodes"),
        (run/"repair_missing_v02/status.json",run/"repair_missing_v02/model/latest.pt",
         run/"repair_missing_v02/verified_episodes"),
        (run/"repair_verified_rear_v01/status.json",run/"repair_verified_rear_v01/model/latest.pt",
         run/"repair_verified_rear_v01/verified_episodes"),
        (run/"verified_pilot50/status.json",run/"verified_pilot50/model/latest.pt",
         run/"verified_pilot50/verified_episodes"),
    )
    finished=[]
    for status_file,checkpoint,data in locations:
        if not status_file.is_file():
            continue
        status=json.loads(status_file.read_text(encoding="utf-8"))
        if status.get("phase")!="training_finished":
            continue
        if status.get("accepted")!=50 or Path(status["checkpoint"]).resolve()!=checkpoint.resolve():
            raise ValueError(f"Training receipt has unexpected data or checkpoint: {status_file}")
        finished.append((checkpoint.resolve(strict=True),data))
    if len(finished)!=1:
        raise ValueError("Exactly one official 50-episode training run must be finished")
    return finished[0]


def check_cohort(run,data,weights):
    original=json.loads((run/"episodes/plan.json").read_text(encoding="utf-8"))
    plan=json.loads((data/"plan.json").read_text(encoding="utf-8"))
    if len(original)!=50 or plan!=original:
        raise ValueError("Training plan differs from the locked 50-case cohort")
    accepted=json.loads((data/"progress.json").read_text(encoding="utf-8"))
    if len(accepted)!=50 or any(r.get("status")!="accepted" for r in accepted):
        raise ValueError("The 50-case cohort has not been fully accepted")
    if {r["job"]["id"]:r["job"] for r in accepted}!={j["id"]:j for j in original}:
        raise ValueError("Accepted job identities do not match the original plan")
    if weights.get("smoke_only") is not False or weights.get("epoch",0)<1:
        raise ValueError("Not an official trained checkpoint")
    for split,count in (("train",41),("validation",9)):
        expected=sorted(x["id"] for x in original if x["split"]==split)
        key="train" if split=="train" else "validation"
        ids_key="training_episode_ids" if split=="train" else "validation_episode_ids"
        actual=sorted(weights.get(ids_key,[]))
        if len(expected)!=count or expected!=actual or weights.get(f"{key}_episode_count")!=count:
            raise ValueError(f"Checkpoint episode IDs differ from the locked {split} split")


def resolve_weights(run, label):
    checkpoint,data=resolve_artifacts(run)
    if label=="initial":
        return checkpoint,data,None
    model=run/"continuation125_v01/model"
    metrics=json.loads((model/"metrics.json").read_text(encoding="utf-8"))
    if [row["epoch"] for row in metrics]!=list(range(1,126)):
        raise ValueError("Expected the completed 125-epoch continuation")
    if label=="latest":
        return (model/"latest.pt").resolve(strict=True),data,metrics[-1]["epoch"]
    if label!="best-val":
        raise ValueError("Unknown checkpoint selection")
    best=min(metrics,key=lambda row:row["validation_epsilon_mse"])
    if best!=json.loads((model/"best_validation.json").read_text(encoding="utf-8")):
        raise ValueError("Best-validation receipt does not match training metrics")
    return (model/"best_val.pt").resolve(strict=True),data,best["epoch"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--check-only",action="store_true")
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--base-hold",action="store_true")
    p.add_argument("--weights",choices=("initial","latest","best-val"),default="initial")
    args=p.parse_args()
    run=args.run.resolve(strict=True)
    checkpoint,data,epoch=resolve_weights(run,args.weights)
    weights=torch.load(checkpoint,map_location="cpu",weights_only=True)
    check_cohort(run,data,weights)
    if epoch is not None and weights["epoch"]!=epoch:
        raise ValueError("Checkpoint epoch does not match the continuation receipt")
    del weights
    print(json.dumps(dict(checkpoint=str(checkpoint),data=str(data),action="validate" if args.check_only else "evaluate")),flush=True)
    if args.check_only:
        return 0
    evaluator=Path(__file__).resolve().with_name("evaluate_depth_grasp_dit.py")
    argv=[sys.executable,"-u","-B",str(evaluator),"--checkpoint",str(checkpoint),"--output",str(args.output)]
    if args.resume:
        argv.append("--resume")
    if args.preflight:
        argv.append("--preflight")
    if args.base_hold:
        argv.append("--base-hold")
    return subprocess.run(argv,check=False).returncode


if __name__=="__main__":
    sys.exit(main())
