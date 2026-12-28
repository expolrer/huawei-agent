"""Fail closed unless every requested product has a disjoint, verified split."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ITEMS = ("fanta", "nivea", "stars", "nestle", "slam")


def validate(root):
    records = []
    missing = []
    for item in ITEMS:
        folder = root/"data"/("fanta_100" if item == "fanta" else item+"_75")
        train_count = 50 if item == "fanta" else 25
        path = folder/"split_manifest.json"
        if not path.exists():
            missing.append(item)
            continue
        manifest = json.loads(path.read_text())
        for split, count in (("train",train_count),("validation",50)):
            rows = manifest[split]["episodes"]
            if len(rows) != count or len({int(r["seed"]) for r in rows}) != count:
                raise ValueError(f"{item}: wrong episode count for {split}")
            for row in rows:
                report = json.loads(Path(row["report"]).read_text())
                if not report.get("verified") or not Path(row["npz"]).is_file():
                    raise ValueError(f"{item}: unverified/missing demonstration {row['seed']}")
        train = {int(r["seed"]) for r in manifest["train"]["episodes"]}
        val = {int(r["seed"]) for r in manifest["validation"]["episodes"]}
        if train & val:
            raise ValueError(f"{item}: seed leakage")
        if item != "fanta" and set(manifest["train_layouts"]) & set(manifest["validation_layouts"]):
            raise ValueError(f"{item}: scene/seed leakage")
        train_name = f"train_{train_count}.zarr"
        for name, count in ((train_name,train_count),("val_50.zarr",50)):
            meta = folder/name/"meta/episode_ends/.zarray"
            if not meta.exists() or json.loads(meta.read_text())["shape"] != [count]:
                raise ValueError(f"{item}: assembled Zarr has wrong episode count")
        records.append({"item":item,"manifest":str(path),
                        "manifest_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                        "train_seeds":sorted(train),"validation_seeds":sorted(val),
                        "train_zarr":str(folder/train_name),"train_count":train_count,
                        "split_unit":manifest["split_unit"],
                        "validation_zarr":str(folder/"val_50.zarr")})
    return {"required_items":list(ITEMS),"ready":not missing,"missing_items":missing,
            "datasets":records,"fanta_role":"50 training trajectories included, independent 50-seed retention test",
            "training_trajectories":sum(r["train_count"] for r in records),"expected_training_trajectories":150}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=validate(Path(__file__).resolve().parent)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    temporary=a.output.with_name(a.output.name+f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(result,indent=2)+"\n")
    temporary.replace(a.output)
    print(json.dumps(result),flush=True)
    if not result["ready"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
