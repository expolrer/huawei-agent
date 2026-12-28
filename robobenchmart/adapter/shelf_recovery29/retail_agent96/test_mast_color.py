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
plan=json.loads(Path(os.environ.get('ORDER_FILE',here/'dispatch01/order/tasks.json')).read_bytes())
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
mode=sys.argv[2]
assert mode in ('test','demo','full')
from mast_render_v2 import render

def stage(env,shelf,products,record,key,profile,front,impulse,out,*args,**kwargs):
    assert len(products)==108
    from drive_head import Drive
    from live_mast_v2 import attach_mast
    from mast_complete import overlaps
    from order_movie import aim
    drive=Drive(env,profile,job['station'],shelf,products,folder/'drive.json')
    mast=attach_mast(env)
    assert mast is attach_mast(env)
    samples=[]
    def check(sim,phase):
        h=float(drive.hold.joints_now()[3])
        err=np.linalg.norm(mast.parts[1].pose.p-mast.parts[0].pose.p)-h/3
        assert abs(err)<.0001 and overlaps(h).min()>.104
        samples.append([h,float(err)])
    drive.record=check
    from dataset_station import STATION
    drive.lock(STATION[:3],True)
    drive.lift(.90)
    drive.save()
    sim=env.unwrapped.scene.sub_scenes[0]
    cam=sim.add_camera('high',1920,1440,1.06,.07,10.)
    aim(cam,scene.matrix(shelf),[-2.22,-1.91,1.37],[.165,-1.27,1.015])
    sim.update_render()
    cam.take_picture()
    rgb=cam.get_picture('Color')[:,:,:3]
    assert cv2.imwrite(str(folder/'check_900.jpg'),(rgb[:,:,::-1] if rgb.dtype==np.uint8 else (np.clip(rgb[:,:,::-1],0,1)*255).astype('uint8')),[cv2.IMWRITE_JPEG_QUALITY,97])
    print('verified',len(samples),samples[-1],np.max(np.abs(np.array(samples)[:,1])),flush=True)
    return dict(case=key,impulse='none',active_view=dict(status='render_only'),samples=[dict(mode=mode,status='render_only')])
db=json.loads((here/'inventory.json').read_bytes())
job=plan[0]
scene.trial=stage
args=[entry,'--root',root,'--aligned-stations',stations,'--planner',planner,'--level','1.0','--host','96',
    '--side-bottle',plan[0]['sku'],'--shelf-bases','recovery','--live-outward-refit','--can-quiet','--row-gap3','--gap-center','--out',folder/'sim']
for flag,name in [('axis-close','gapCenter96.TVBakOOT'),('load-proof','centerClose96.ehaD9PoU'),('exit-proof','centerLoad96.rnS1FjES'),
                  ('snapshot','centerExit96.p0roXQhh'),('return-proof','centerBridge96.NdXiyeHb')]:
    args.extend(['--can-'+flag,runs/name/'recovery/full_shelf_visual_readback.json'])
sys.argv=list(map(str,args))
runpy.run_path(str(entry),run_name='__main__')
