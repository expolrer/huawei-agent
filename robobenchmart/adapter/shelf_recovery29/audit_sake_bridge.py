"""Run in recovery_v02 with the updated audit_can_axis on PYTHONPATH."""
import sys
from pathlib import Path
import json
from audit_can_axis import track as canonical_track
from can_visual_closure import *
from recovery import Rejected
from radial_pose import RadialProfile
case=sys.argv[1] if len(sys.argv)>1 else 'SakeBottle'
indices={'SakeBottle':(0,1,3),'AmberLagerBottle':(1,3,4),'PearCiderBottle':(0,1)}
assets=Path('../../shelf_recovery_assets_v01')
model=RadialProfile.from_glb(package_asset(assets,case))
for i in indices[case]:
 folder=Path(f'trimPulse29.hh5FhcUY/fixture_{i}/vision/{case}_tip')
 t=json.load(open(folder/'visual_trial.json'))
 frame=np.array(t['shelf_from_world'])
 nominal=np.array(t['nominal_box_shelf_m'])
 search=np.array(t['search_box_shelf_m'])
 shelf=load_mesh(folder.parent/"scene/shelf_metal_lateral_gap2.glb")
 before=read_views(folder/"upright.npz",frame)
 frames={k:read_views(folder/(k+".npz"),frame) for k in FRAMES}
 region=search.copy()
 region[:,0]+=np.array([-1,1])*model.z[-1]
 for views in frames.values():exclude_shelf(views,shelf,region)
 fit,cloud=canonical_track(before,frames,nominal,search,model,frontal=True,bridge=True,canonical=True)
 for bad in (dict.fromkeys(FRAMES,before),dict(zip(FRAMES,reversed(frames.values())))):
    try:
        canonical_track(before,bad,nominal,search,model,frontal=True,bridge=True,canonical=True)
    except Rejected:
        continue
    raise AssertionError("negative accepted")
 # Ground truth only for scoring after sensor-only inference.
 v=np.asarray(t["fixture_audit_only"]["settled"])
 print(json.dumps(dict(case=case,index=i,points=len(cloud),axis_deg=float(np.degrees(np.arccos(
     np.clip(np.dot(v[:3,2],fit['upright']),-1,1)))),
     origin_mm=float(1000*np.linalg.norm(fit['origin_m']-v[:3,3])),motion_authorized=False)))
