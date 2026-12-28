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
plan=json.loads((here/'dispatch01/order/tasks.json').read_bytes())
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
original_trial=scene.trial
recording=None
step=StationHold.step
def capture(self,*args,**kwargs):
    global recording
    result=step(self,*args,**kwargs)
    if self.samples>=300:
        obs=self.env.get_obs()['sensor_data']
        panels=[as_array(obs[CAMERAS[k]]['rgb'])[0,:,:,:3] for k in ('head','wrist')]
        color=np.hstack([cv2.resize(x,(640,480)) for x in panels])
        if recording is None:
            recording=cv2.VideoWriter(str(folder/'coffee.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),1/self.env.control_timestep,(1280,480))
            if not recording.isOpened():raise OSError('video')
        recording.write(cv2.cvtColor(color,cv2.COLOR_RGB2BGR))
    return result
# Motion-only preflight; no video.
from inspect_coffee import route
from dataset_station import dataset_reset
from full_shelf_visual_probe import capture
from scipy.spatial.transform import Rotation
import sapien
db=json.loads((here/'inventory.json').read_bytes())
def stage(env,shelf,products,record,key,profile,front,impulse,out,*args,**kwargs):
    out.mkdir()
    scan=args[1] if len(args)>1 else kwargs['scan']
    slot=db[job['slot']]
    assert len(products)==108 and record['actor']==slot['actor']
    from drive_head import Drive
    drive=Drive(env,profile,job['station'],shelf,products,folder/'drive.json')
    world=scene.matrix(shelf)
    actor=products[slot['actor']]
    if config[job['slot']]=='fallen':
        # Static lateral placement in the independent fixture, before observation.
        pose=np.eye(4)
        pose[:3,:3]=Rotation.from_euler('ZY',[8.4,90],degrees=True).as_matrix()
        pose[:3,3]=np.array(slot['nominal_center_shelf_m'])+[.0347,.0003,-.105/2+.027+.001]
        w=world@pose
        actor.set_pose(sapien.Pose(p=w[:3,3],q=np.roll(Rotation.from_matrix(w[:3,:3]).as_quat(),1)))
    elif config[job['slot']]!='upright':
        raise ValueError('unsupported initial condition')
    try:
        for _ in range(100):drive.tick()
        drive.approach(job['station'])
    finally:drive.save()
    hold=StationHold(env)
    hold.command[8:10]=drive.head
    from short_bottle_upright_audit import read_views
    from static_can import locate
    import can_axis_sequence
    inv=np.linalg.inv(world)
    before=read_views(next((here/'dispatch01/upright').rglob('first_view.npz')),inv)
    nominal,search=scene.nominal_and_search_boxes(record,front)
    search=search.copy()
    search[:,0]+=[-.075,.075]
    for _ in range(180):hold.step()
    # Existing reader uses these names for the post-disturbance observation sequence.
    for tick in range(1,101):
        hold.step()
        if tick==4:scene.capture(hold.env.get_obs(),out/'early_004.npz',include_right_head=True)
        if tick in (5,10,20,40,60,80,100):
            obs=hold.env.get_obs()
            scene.capture(obs,out/f'disturbed_{tick:03}.npz',include_right_head=True)
    with np.load(out/'disturbed_100.npz') as data:decision=route(job,slot,data,inv)
    (folder/'decision.json').write_text(json.dumps(decision,indent=2))
    if decision['skill']!='recover_and_carry':raise RuntimeError('not a recovery')
    def stationary(before,frames,nominal,search,model,profile):
        rows=[]
        for tick,views in frames.items():
            row=locate(before,views,search,model,profile)
            rows.append(dict(tick=tick,**row))
        final=rows[-1]['fit']
        for r in rows:
            other=r['fit']
            if np.linalg.norm(np.subtract(other['origin_m'],final['origin_m']))>.003 or np.dot(other['upright'],final['upright'])<.999:
                raise RuntimeError('can still moving')
        end=np.array(final['origin_m'])+model.z[-1]*np.array(final['upright'])
        inside=bool(np.all((np.array([final['origin_m'],end])>=search[0])&(np.array([final['origin_m'],end])<=search[1])))
        if not inside:raise RuntimeError('outside search')
        seq=dict(status='axis_tracked_offline',source='static_depth_sequence',frames=rows,end_m=end.tolist(),end_depth=rows[-1]['end_depth'],axis_inside_search=inside,commands=0)
        (folder/'static_axis.json').write_text(json.dumps(seq,indent=2))
        return seq
    can_axis_sequence.track=stationary
    return dict(case=key,impulse='none',active_view=decision,samples=[decision])
scene.trial=stage
args=[entry,'--root',root,'--aligned-stations',stations,'--planner',planner,'--level','1.0','--host','96',
    '--side-bottle',plan[0]['sku'],'--shelf-bases','recovery','--live-outward-refit','--can-quiet','--row-gap3','--gap-center','--out',folder/'sim']
for flag,name in [('axis-close','gapCenter96.TVBakOOT'),('load-proof','centerClose96.ehaD9PoU'),('exit-proof','centerLoad96.rnS1FjES'),
                  ('snapshot','centerExit96.p0roXQhh'),('return-proof','centerBridge96.NdXiyeHb')]:
    args.extend(['--can-'+flag,runs/name/'recovery/full_shelf_visual_readback.json'])
sys.argv=list(map(str,args))
try:
    runpy.run_path(str(entry),run_name='__main__')
finally:
    if recording is not None: recording.release()
