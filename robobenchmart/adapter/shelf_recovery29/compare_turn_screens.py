"""Read-only comparison of passive full-stock turn runs. Never registers a path."""
import hashlib
import json
from pathlib import Path
import numpy as np
from fallen_transfer import registered_scene, registered_entry_check


def paths(plan):
    row=plan["candidates"][plan["checked_recipe"]["candidate_index"]]
    carry=row["carry_preview"]
    phases=carry["completed_prefix"]
    arms=carry["prefix_arm_paths_rad"]
    if len(phases)!=len(arms) or len(set(phases))!=len(phases):
        raise ValueError("ambiguous phase sequence")
    return [("approach",row["approach"]["arm_path_rad"]),*zip(phases,arms),
            ("return_hover",carry["arm_path_rad"])]


def compare(old,new):
    a,b=paths(old),paths(new)
    if [k for k,_ in a]!=[k for k,_ in b]:
        raise ValueError("different transfer phases")
    result={}
    for (key,left),(_,right) in zip(a,b):
        x,y=np.asarray(left,float),np.asarray(right,float)
        for path in (x,y):
            if path.ndim!=2 or not len(path) or path.shape[1]!=7 or not np.isfinite(path).all():
                raise ValueError("invalid arm path")
        result[key]=dict(knots=[len(x),len(y)],end_mrad=float(np.max(abs(x[-1]-y[-1]))*1000),
                         max_mrad=float(np.max(abs(x-y))*1000) if x.shape==y.shape else None)
    return result


def review(initial,reviewed,station):
    station_sha=hashlib.sha256(station.read_bytes()).hexdigest()
    old,new=[json.loads((d/"full_shelf_visual_readback.json").read_bytes()) for d in (initial,reviewed)]
    if old["aligned_stations_sha256"]!=station_sha or old["loaded_product_actors"]!=108:
        raise ValueError("initial station mismatch")
    for trial in new["trials"]:
        case=trial["case"]
        previous,=[r for r in old["trials"] if r["case"]==case]
        d=reviewed/(case+"_tip")
        slot=registered_scene(d,case,station_sha)
        if tuple(previous["slot"])!=slot or previous["nominal_box_shelf_m"]!=trial["nominal_box_shelf_m"]:
            raise ValueError("different target slot")
        raw=[(d/name).read_bytes() for name in ("dry_grasp.json","tip_sweep.json")]
        plan,sweep=map(json.loads,raw)
        registered_entry_check(plan,sweep,case)
        original=json.loads((initial/d.name/"dry_grasp.json").read_bytes())
        yield dict(case=case,slot=slot,sha256=[hashlib.sha256(x).hexdigest() for x in raw],
                   phases=compare(original,plan),motion_authorized=False)
