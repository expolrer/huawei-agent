"""Check explicit depth target observations on the sealed training cohort."""

import argparse
import json
from pathlib import Path

import numpy as np

from align_depth_grasp_opening import read_aligned
from depth_grasp_target_anchor import digest, load
from depth_grasp_target_observation import load_episode_features


def audit(rebuilt, aligned):
    protocol=load(rebuilt/"collection/protocol.json")
    records,view=read_aligned(rebuilt,load(rebuilt/"training_manifest.json")["examples"],aligned)
    forbidden=set(map(tuple,protocol["excluded_validation_columns"]))
    if any((r["job"]["level"],r["job"]["column"]) in forbidden or digest(Path(r["file"]))!=r["sha256"]
           for r in records):
        raise ValueError("Target observation audit changed data identity or included held-out columns")
    extra=load_episode_features(rebuilt,records)
    cases=[]
    for r in records:
        with np.load(r["file"],allow_pickle=False) as f:
            close=int(np.flatnonzero(f["phase"]==1)[0])
        obs=extra[r["file"]]
        j=r["job"]
        cases.append(dict(level=j["level"],column=j["column"],row=j["row"],sku=j["sku"],frames=len(obs),
            valid=int(obs[:,-1].sum()),initial_visible=bool(obs[0,-1]),close_visible=bool(obs[close,-1]),
            initial_head_target_depth_mm=float(1000*obs[0,2]),
            initial_wrist_target_distance_mm=float(1000*np.linalg.norm(obs[0,3:6])),
            recorded_close_wrist_target_distance_mm=float(1000*np.linalg.norm(obs[close,3:6]))))
    return dict(training_view_sha256=view,episodes=len(cases),frames=sum(x["frames"] for x in cases),
        visible_frames=sum(x["valid"] for x in cases),visible_initial=sum(x["initial_visible"] for x in cases),
        visible_recorded_close=sum(x["close_visible"] for x in cases),excluded_validation_columns=len(forbidden),cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuilt",type=Path,required=True)
    p.add_argument("--aligned",type=Path,required=True)
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
