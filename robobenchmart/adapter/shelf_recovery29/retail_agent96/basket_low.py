"""Live coffee righting -> basket handoff diagnostic; never retire inventory."""
import os, runpy, sys, json, fcntl, subprocess
from pathlib import Path

here=Path(__file__).resolve().parent
runs=here.parent
root=runs.parent
source=runs/'verticalRelease96.2MrZfROA'
entry=source/'short_bottle_trial96.py'
planner=root/'recovery_full_shelf.Je35cnRJ/frozen_fixture/frame_consistent_planner.py'
stations=runs/'align.4otWrxVl/work/aligned_stations.json'
plan=json.loads((here/'order04/tasks.json').read_bytes())
if (plan[0]['slot'],plan[0]['sku'])!=('3-7-1','BlackCoffeeCan'):
    raise ValueError('incompatible order')
lock=(runs/'.recovery_gpu.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip():
    raise RuntimeError('GPU busy')
folder=Path(sys.argv[1]).resolve()
folder.mkdir()
os.environ.update(MS_ASSET_DIR=str(root/'sim_runtime_v01/ms_assets'),XDG_CACHE_HOME=str(runs/'cache'),
    CUDA_VISIBLE_DEVICES='0',VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
sys.path[:0]=[str(x) for x in [source,runs/'cola_oblique-heel96.ZdCfa2MJ',runs/'bottle_inboard96.ecHSO5nU',
    runs/'cola_outer_staged_close.MMXOO30q',runs/'lit_shoulder_bump_upper_entry.2VH9Rj7W',
    runs/'lit_shoulder_bump_depth_refit.FOsA6dhN',root/'development_source',planner.parent.parent]]
import numpy as np
import full_shelf_recipe_close96 as skills
import cv2, full_shelf_visual_probe as scene
from full_shelf_temporal_track import refine_sim_landing
from probe_disturbance import StationHold
from dataset_station import CAMERAS, as_array
config=json.loads((here/'fixture.json').read_bytes())
job=plan[0]
if len(sys.argv)>2:
    config[job['slot']]=sys.argv[2]
original_trial=scene.trial
from inspect_coffee import route
from dataset_station import dataset_reset
from full_shelf_visual_probe import capture
from scipy.spatial.transform import Rotation
import sapien
db=json.loads((here/'inventory.json').read_bytes())
def staged_scene(env,shelf,products,record,key,profile,front,impulse,out,*args,**kwargs):
    out.mkdir()
    slot=db[job['slot']]
    assert len(products)==108 and record['actor']==slot['actor']
    lift=.015
    dataset_reset(env,dict(profile,lift_m=lift))
    world=scene.matrix(shelf)
    actor=products[slot['actor']]
    if config[job['slot']]=='fallen':
        # Static lateral placement in the independent fixture, before observation.
        pose=np.eye(4)
        pose[:3,:3]=Rotation.from_euler('y',90,degrees=True).as_matrix()
        pose[:3,3]=np.array(slot['nominal_center_shelf_m'])+[.035,0,-.105/2+.027+.001]
        w=world@pose
        actor.set_pose(sapien.Pose(p=w[:3,3],q=np.roll(Rotation.from_matrix(w[:3,:3]).as_quat(),1)))
    elif config[job['slot']]!='upright':
        raise ValueError('unsupported initial condition')
    hold=StationHold(env)
    for _ in range(180):hold.step()
    from basket_ik import scan
    h=json.loads((here/'run02/handoff.json').read_bytes())
    assert np.max(abs(world-h['frame']))<.001
    c=skills.SharedExitCheck(env,actor,world,planner)
    print('initial',c.start,hold.joints_now())
    idx=np.array(hold.indices[4:])-4
    assert list(idx[:7])==list(c.indices) and sorted(idx[7:])==sorted(c.jaws)
    c.start[idx]=h['joints'][4:]
    assert min(idx)>=0
    print('indices',idx,c.jaws)
    virtual=np.array(h['fit']['pose'])
    virtual[2,3]+=lift-h['joints'][3]
    scan(c,virtual,folder)
    return dict(case=key,impulse=impulse,active_view={'status':'probe'},samples=[{}])
scene.trial=staged_scene
args=[entry,'--root',root,'--aligned-stations',stations,'--planner',planner,'--level','1.0','--host','96',
    '--side-bottle',plan[0]['sku'],'--shelf-bases','recovery','--live-outward-refit','--can-quiet','--row-gap3','--gap-center','--out',folder/'sim']
for flag,name in [('axis-close','gapCenter96.TVBakOOT'),('load-proof','centerClose96.ehaD9PoU'),('exit-proof','centerLoad96.rnS1FjES'),
                  ('snapshot','centerExit96.p0roXQhh'),('return-proof','centerBridge96.NdXiyeHb')]:
    args.extend(['--can-'+flag,runs/name/'recovery/full_shelf_visual_readback.json'])
sys.argv=list(map(str,args))
runpy.run_path(str(entry),run_name='__main__')
