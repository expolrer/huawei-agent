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
assert hashlib.sha256((parent/'sakeAblate29.GAqhMaCA/screen.log').read_bytes()).hexdigest()=='63ea7cbf3d29ca51714e9afe74b97bfa6c78defc8f84ea07e75dc76440073f8e'
# Matched wrist candidates shared across fixtures. Preserve every rejection.
grid = [(60,a,t,d,0) for a in (54,55,56,56.5) for t in (-4,-6) for d in (22.5,23.5,25.5)]
print(json.dumps(dict(grid=grid,arm_commands=0)),flush=True)
for r in f.schedule(parent):
    if not r["eligible"] or r["case"] not in ("AmberLagerBottle","SakeBottle"):
        continue
    folder,_,trial,obs=f.inputs(parent,r)
    frozen=[]
    for arg in grid:
        entry=dict(case=r['case'],index=r['index'],params=arg,motion_authorized=False)
        try:
            paths,ends,radius=f.plan(folder,trial,obs,arg)
            entry.update(visual=paths,visual_ok=f.bilateral(paths))
            frozen.append((entry,ends,radius))
        except f.Rejected as e:
            frozen.append((dict(entry,visual_ok=False,error=str(e)),[],None))
    saved=next(x for x in rows if x["case"]==r["case"] and x["index"]==r["index"])
    archive=json.loads(f.checked(folder/"posthoc_geometry.json",saved["archive_sha"]))
    for entry,ends,radius in frozen:
        if len(ends)==2:
            scores=[[p[0],24,0,f.closure_screen(archive,m[:3,3],m[:3,:3],radius,dense=True)]
                    for p,m in zip(entry["visual"],ends)]
            entry.update(hull_ok=f.bilateral(scores),hull=scores)
        print(json.dumps(entry,allow_nan=False),flush=True)
print("complete",flush=True)
