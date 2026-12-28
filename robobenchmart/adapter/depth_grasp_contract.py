"""Single-frame depth pilot contract and fixed cohort for the beverage shelf."""
import json
from pathlib import Path

import numpy as np

SCENE_ROOT="/work/robot/robobenchmart-dexgraspvla/data/assorted_beverage_shelf_v4_179rht7v"
SEED=20261114
CLASSES=("upright_round",)
ACTION_HORIZON=16
EXECUTION_CHUNK=6

def cohort(manifest, seed=SEED):
    groups={}
    for p in manifest["placement_records"]:
        groups.setdefault((p["level"],p["row"]),[]).append(p)
    rng=np.random.default_rng(seed)
    pairs=sorted(groups)
    bonus=set(rng.choice(len(pairs),5,replace=False))
    jobs=[]
    for group_index,k in enumerate(pairs):
        candidates=sorted(groups[k],key=lambda p:p["column"])
        ids=rng.permutation(len(candidates))
        # Keep one independently selected episode per stratum for validation.
        for i,j in enumerate(ids[:5+(group_index in bonus)]):
            jobs.append({**candidates[j],"split":"validation" if i==0 else "train"})
    rng.shuffle(jobs)
    for i,job in enumerate(jobs):
        vals=rng.uniform(-1,1,4)*np.array([.015,.012,np.deg2rad(1.),.008])
        job.update(id=i,seed=seed+i,errors=vals.tolist(),geometry=CLASSES[0])
    assert len(jobs)==50 and len({j["actor"] for j in jobs})==50
    return jobs

def fill_depth(raw, min_mm, max_mm, max_step_mm):
    """Conservative nearest-neighbor consensus; never label an unsupported hole valid."""
    raw=np.asarray(raw)
    if raw.ndim!=2 or raw.dtype.kind not in "iu":
        raise ValueError("Expected a metric integer millimeter depth image")
    valid=(raw>=min_mm)&(raw<=max_mm)
    x=np.where(valid,raw,0).astype(np.uint16)
    p=np.pad(x,1)
    a=np.stack([p[:-2,1:-1],p[2:,1:-1],p[1:-1,:-2],p[1:-1,2:]])
    n=(a>0).sum(axis=0)
    lo=np.where(a>0,a,65535).min(axis=0).astype(np.int32)
    hi=a.max(axis=0).astype(np.int32)
    add=(~valid)&(n>=3)&(hi-lo<=max_step_mm)
    x[add]=(a.sum(axis=0)[add]//n[add]).astype(np.uint16)
    return x,valid.astype(np.uint8),(valid|add).astype(np.uint8)

def tensor_depth(raw, head):
    lim=(200,3500,25) if head else (20,1800,16)
    return fill_depth(raw,*lim)

def action_window(actions,t,horizon=ACTION_HORIZON):
    end=min(t+horizon,len(actions))
    values=actions[t:end]
    if len(values)==0:
        raise IndexError(t)
    target=np.concatenate([values,np.repeat(values[-1:],horizon-len(values),axis=0)])
    valid=np.arange(horizon)<len(values)
    return target,valid

def save_json(path, record):
    tmp=Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)
