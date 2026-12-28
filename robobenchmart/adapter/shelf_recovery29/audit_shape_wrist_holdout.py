"""Offline: fit original front slot with two heads, score fixed wrist rays only."""
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
from full_shelf_visual_probe import package_asset
from full_shelf_temporal_track import prepare_landing_depth, radial_depth, ring_profile
from radial_pose import RadialProfile
from shape_skill import placement_profile,profile_home_views
from short_bottle_upright_audit import read_views
from supported_center import can_home
from wine_landing29 import home_from_views
from recovery import Rejected


def wrist_scores(profile, wrist, origin):
    z,_,k,cam=wrist
    pose=np.eye(4)
    pose[:3,3]=origin
    depths=[]
    for delta in ((0,0,0),(-.006,0,0),(.006,0,0),(0,-.006,0),(0,.006,0)):
        q=pose.copy()
        q[:3,3]+=delta
        depths.append(radial_depth(profile,q,z.shape,k,cam))
    # Every candidate uses the same sensor rays, including silhouette changes.
    rays=np.any(np.isfinite(depths),axis=0)&np.isfinite(z)&(z>.08)
    scores=[int(np.sum(abs(d[rays]-z[rays])<=.001)) for d in depths]
    return dict(rays=int(rays.sum()),matches=scores,margin=scores[0]-max(scores[1:]))


def run(root, assets):
    rows={}
    for trial in json.loads((root/"full_shelf_visual_readback.json").read_bytes())["trials"]:
        case=trial["case"]
        sku={"cola":"CocaColaPETProxy","lit":"LitEnergyDrinkClassic"}.get(case,case)
        if sku in rows or not sku.isalnum():
            raise ValueError("duplicate or invalid product")
        row=rows[sku]={}
        before=read_views(root/(case+"_tip")/"upright.npz",np.array(trial["shelf_from_world"]),match_sensor=True)
        nominal=np.array(trial["nominal_box_shelf_m"])
        path=package_asset(assets,sku)
        mesh=trimesh.load(path,force="mesh")
        model=RadialProfile.from_glb(path)
        row["method"]=prepare_landing_depth(mesh,model)
        heads={k:before[k] for k in ("head","right_head")}
        try:
            if placement_profile(model)["barrel"]:
                bounds=can_home(heads,nominal,model,dict(shape_release=True,contact_barrel=True))
            else:
                bounds=home_from_views(profile_home_views(heads),nominal,model,placement=True)
            origin=np.r_[np.mean(bounds,axis=1),nominal[0,2]+.004]
            row.update(wrist_scores(ring_profile(mesh,mean_facets=True),
                                    profile_home_views(before)["wrist"],origin))
        except Rejected as exc:
            row["rejected"]=str(exc)
    if len(rows)!=36:
        raise ValueError("incomplete catalog")
    return rows


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False))
