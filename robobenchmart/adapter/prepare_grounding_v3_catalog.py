"""Package only training-derived RGB/alpha exemplars, never audit images."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from grounding_v3 import PRODUCTS, VERSION


def main(source,snapshots,output):
    output.mkdir(parents=True,exist_ok=True)
    manifest={"version":VERSION,"source_split":"train","products":{},"files":{}}
    for item in PRODUCTS:
        examples=sorted((snapshots/item).glob("seed_*_initial.npz"))[:2]
        if len(examples)!=2:
            raise ValueError("Two training references per item are required")
        provenance=[]
        for path in examples:
            with np.load(path) as data:
                if str(data["split"])!="train":
                    raise ValueError("Validation image cannot be a catalog reference")
                provenance.append({"snapshot":str(path),"episode":str(data["source_episode"])})
        manifest["products"][item]=provenance
        for suffix in ("_reference.png","_reference_template.png","_reference_alt.png","_reference_alt_template.png"):
            path=source/(item+suffix)
            target=output/path.name
            if target.exists() and target.read_bytes()!=path.read_bytes():
                raise ValueError("Refusing to overwrite a different frozen catalog")
            shutil.copyfile(path,target)
            manifest["files"][path.name]=hashlib.sha256(target.read_bytes()).hexdigest()
    (output/"catalog_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"catalog":str(output),"training_only":True,"files":len(manifest["files"])}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--snapshots",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    main(args.source.resolve(),args.snapshots.resolve(),args.output.resolve())
