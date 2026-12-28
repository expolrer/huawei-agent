"""Offline multi-resolution depth review of a held bottle. No simulator controls."""
from pathlib import Path
import json
import numpy as np
import trimesh
from full_shelf_visual_probe import package_asset
from fallen_transfer import centered_side_estimate,entry_pixels,side_depth_profile
from inspect_rest_stereo import verify_detail
from short_bottle_upright_audit import read_views
from full_shelf_temporal_track import contact_triangulation,prepare_landing_depth
from full_shelf_recipe_close96 import matched_rest_axis
from radial_pose import RadialProfile
from recovery import Rejected


def review(root,project):
    doc=json.loads((root/"full_shelf_visual_readback.json").read_bytes())
    t,=doc["trials"]
    active=t["active_view"]
    audit=active["return_preview"]
    if (audit["stage"]!="hover" or not active["compound_transfer"]
            or audit["aisle"]["refinement"]["status"]!="held_profile_consistent"):
        raise ValueError("missing verified aisle observation")
    def load(name):
        return read_views(root/(t["case"]+"_tip")/(name+".npz"),np.asarray(t["shelf_from_world"]))
    first,ref,aisle,base,detail=map(load,("upright","disturbed_100","recipe_return_aisle",
                                         "recipe_return_hover","recipe_hover_detail"))
    verify_detail(base,detail)
    source=package_asset(project/"shelf_recovery_assets_v01",t["case"])
    mesh=trimesh.load(source,force="mesh")
    model=RadialProfile.from_glb(source)
    method=prepare_landing_depth(mesh,model)
    profile=side_depth_profile(mesh,model)
    proposal,points=centered_side_estimate(first,ref,np.array(t["nominal_box_shelf_m"]),profile,with_points=True)
    _,pixels=entry_pixels(first,ref,profile,proposal,points)
    colors=np.array([ref[c][1][y,x] for c,y,x in pixels])
    # Predict the initial fit only from camera extrinsics and the last verified view.
    seed=base["wrist"][3]@np.linalg.solve(aisle["wrist"][3],np.array(audit["aisle"]["refinement"]["pose"]))
    result=dict(case=t["case"],method=method,motion_authorized=False,consistent=False)
    fits={}
    for name,views in (("base",base),("detail",detail)):
        log={}
        try:
            fit=contact_triangulation(views,seed.copy(),mesh,colors,log,pooled=True)
            fits[name]=fit
            result[name]=dict(status=fit["status"],tilt_deg=fit["tilt_deg"],origin_m=np.array(fit["pose"])[:3,3].tolist())
        except Rejected as exc:
            result[name]=dict(status="rejected",reason=str(exc))
        result[name]["height_counts"]={k:log.get(k) for k in ("head","right_head","wrist")}
    live=audit.get("hover",{}).get("wrist",{})
    if len(fits)==2 and live.get("status")=="three_view_contact_pose":
        matched_rest_axis(fits,dict(refinement=live))
        result["consistent"]=True
    return result
