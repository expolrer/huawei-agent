"""Screen wrist angles against fingertip-to-shelf spacing after freezing IK."""
from pathlib import Path
import json
import hashlib
import os
import sys

import numpy as np
import trimesh

parent = Path.cwd()
ref = parent / "sakeFacet29.UUn2MsWv"
assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert hashlib.sha256((ref/"sake_facet.py").read_bytes()).hexdigest() == "f72303bbc93ebbd64806b9ac00fb223f5dc55c95818538029979ee773468ef0e"
sys.path.insert(0, str(ref))
import sake_facet as f
from audit_can_pixels import load_mesh

f.sources(f.src, "699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4")
baseline = f.checked(ref/"screen.log", "337f821962c2b5c928dccbada231ee866aa951a0cc7687b9c35b7fa89e2ae838")
rows = [json.loads(x) for x in baseline.splitlines()[2:-1]]
assert len(rows)==60
assert hashlib.sha256((parent/'sakeAblate29.GAqhMaCA/screen.log').read_bytes()).hexdigest()=='63ea7cbf3d29ca51714e9afe74b97bfa6c78defc8f84ea07e75dc76440073f8e'
f.checked(parent/"sakeAngleDepth29.KTIejsyl/screen.log",
          "634c855f241e9d61bce3d63d1c27744a082a01db64ce803dcb59189e298b2093")
control = (60, 56.5, -6, 22.5, 0)
grid = [control] + [(60, a, t, d, 0) for a in (57, 57.5, 58, 59)
                    for t in (-2, -4) for d in (22.5, 23, 23.5, 24, 24.5)]
cases = [r for r in f.schedule(parent) if r["case"] in ("AmberLagerBottle", "SakeBottle")]
assert len(cases) == 10 and sum(r["eligible"] for r in cases) == 6
print(json.dumps(dict(grid=grid, arm_commands=0, motion_authorized=False,
                     fixtures=[(r["case"], r["index"], r["eligible"]) for r in cases])))


def distances(palm, radius, fingers, shelf):
    gaps = []
    for sign, mesh in fingers:
        pose = palm.copy()
        pose[:3, 3] += sign * (.015425 + radius + .002) * palm[:3, 1]
        gaps.append(1000 * shelf.min_distance_single(mesh, transform=pose))
    assert np.isfinite(gaps).all()
    return gaps


for r in cases:
    if not r["eligible"]:
        print(json.dumps(dict(case=r["case"], index=r["index"], precheck=False,
                              contact=r["contact"], below=r["below"], motion_authorized=False)))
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
    assert len(archive["poses"]) == 108 and archive["target"] == trial["neighbor_audit"]["target"]
    shelf = trimesh.collision.CollisionManager()
    mesh_path = folder.parent/"scene/shelf_metal_lateral_gap2.glb"
    shelf.add_object("shelf", load_mesh(mesh_path))
    fingers = []
    for side, sign in (("l", -1), ("r", 1)):
        part, = archive["hand"][side + "_gripper_finger_link"]
        fingers.append((sign, trimesh.convex.convex_hull(np.array(part))))
    for entry, ends, radius in frozen:
        entry.update(shelf_sha=hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
                     archive_sha=saved["archive_sha"])
        if len(ends) == 2:
            scores = [[p[0], 24, 0, f.closure_screen(archive, m[:3, 3], m[:3, :3], radius, dense=True)]
                      for p, m in zip(entry["visual"], ends, strict=True)]
            gaps = [distances(m, radius, fingers, shelf) for m in ends]
            entry.update(hull_ok=f.bilateral(scores), hull=scores, endpoint_mm=gaps)
            if r["case"] == "AmberLagerBottle" and r["index"] == 3 and entry["params"] == control:
                assert abs(np.min(gaps) + 1.2816) < .01, gaps
        print(json.dumps(entry, allow_nan=False), flush=True)
print("complete", flush=True)
