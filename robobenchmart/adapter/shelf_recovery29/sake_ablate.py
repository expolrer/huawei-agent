"""Attribute prediction errors after freezing archived vision-only wrist paths."""
from pathlib import Path
import json
import hashlib
import os
import sys

import numpy as np

parent = Path.cwd()
ref = parent / "sakeFacet29.UUn2MsWv"
assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert hashlib.sha256((ref/"sake_facet.py").read_bytes()).hexdigest() == "f72303bbc93ebbd64806b9ac00fb223f5dc55c95818538029979ee773468ef0e"
sys.path.insert(0, str(ref))
import sake_facet as f

f.sources(f.src, "699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4")
baseline = f.checked(ref/"screen.log", "337f821962c2b5c928dccbada231ee866aa951a0cc7687b9c35b7fa89e2ae838")
rows = [json.loads(x) for x in baseline.splitlines()[2:-1]]
assert len(rows)==60
for r in f.schedule(parent):
    if not r["eligible"] or r["case"] not in ("AmberLagerBottle","SakeBottle"):
        continue
    folder,_,trial,obs=f.inputs(parent,r)
    fit,_,model=obs
    arg=f.grid(r["case"])[0]
    paths,ends,radius=f.plan(folder,trial,obs,arg)
    assert len(ends)==2 and f.bilateral(paths)
    visual=f.visual_matrix(fit)
    pts=model.support_points(128)
    pts[:,:2]/=np.cos(np.pi/128)
    pads=f.hand_mesh(folder.parent/"fetch_basket_lift800.urdf")
    saved,=[x for x in rows if x["case"]==r["case"] and x["index"]==r["index"] and x["params"]==list(arg)]
    archive=json.loads(f.checked(folder/"posthoc_geometry.json",saved["archive_sha"]))
    anchor=np.asarray(archive["poses"][archive["target"]])
    delta=1000*((visual-anchor)@np.array([0,0,.06,1.]))[:3]
    hand_error=max(np.linalg.norm(np.asarray(pads[k][0]).min(0)-np.asarray(archive["hand"][k][0]).min(0)) for k in pads)
    result=dict(case=r["case"],index=r["index"],arm_commands=0,motion_authorized=False,
                error_mm=delta.tolist(),pad_bound_error_mm=hand_error*1000,
                tilt_deg=float(np.degrees(np.arccos(np.clip(visual[:3,2]@anchor[:3,2],-1,1)))),
                axial_pad_mm=[float(delta@m[:3,1]) for m in ends],tests={})
    for key,pose,parts,hand in [
        ("shape_only",visual,archive["parts"],pads),
        ("pose_only",anchor,[pts],pads),
        ("both",anchor,archive["parts"],pads),
        ("full",anchor,archive["parts"],archive["hand"])]:
        shape=dict(target="a",poses={"a":pose},parts=parts,hand=hand)
        scores=[[p[0],24,0,f.closure_screen(shape,m[:3,3],m[:3,:3],radius,dense=True)]
                for p,m in zip(paths,ends)]
        result["tests"][key]=dict(ok=f.bilateral(scores),scores=scores)
    assert result["tests"]["full"]["ok"]==saved["hull_both"]
    print(json.dumps(result,allow_nan=False),flush=True)
print("complete",flush=True)
