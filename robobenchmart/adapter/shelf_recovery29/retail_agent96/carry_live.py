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
def stage(*args,**kwargs):
    disturbance=kwargs['disturbance']
    if config[job['slot']]=='upright':
        def quiet(*a): return None
        quiet.rear_gap3=True
        quiet.verify_quiet_stock=True
        kwargs['disturbance']=quiet
    elif config[job['slot']]!='fallen':
        raise ValueError('unsupported initial condition')
    return original_trial(*args,**kwargs)
scene.trial=stage
def basket(guard,frame,target,planner,candidate,package,grip,model,colors,wrist0,out,report,*,coffee_mesh=None):
    if not guard.held() or report['status']!='coffee_held_upright':
        raise RuntimeError('payload not verified')
    from basket_regrasp import basket_floor_candidates
    env=guard.hold.env
    wrist=skills.sensor_views(env.get_obs(),np.linalg.inv(frame))['wrist']
    fit=refine_sim_landing(wrist,wrist[3] @ np.linalg.inv(wrist0) @ package,coffee_mesh,colors)
    audit=dict(held=True,fit=fit,joints=guard.hold.joints_now().tolist(),frame=frame.tolist(),grip=grip)
    def save():
        (folder/'handoff.json').write_text(json.dumps(audit,default=lambda x:x.tolist(),indent=2))
    save()
    if fit['status']!='held_profile_consistent' or fit['tilt_deg']>8:
        raise RuntimeError('unconfirmed upright handoff')
    checker=skills.SharedExitCheck(env,target,frame,planner)
    audit['basket']=basket_floor_candidates(checker,model,footprint_radius_m=float(model.radius.max()+.003))
    save()
    ref=json.loads((here/'path01/path.json').read_bytes())
    route=np.array(ref['arm'])
    start=guard.hold.joints_now()[4:11]
    limits=np.asarray(checker.pp.joint_limits)[checker.indices]
    if not np.all((route>=limits[:,0])&(route<=limits[:,1])):raise RuntimeError('arm bounds')
    audit['lane']=guard.shelf_arm_frames.audit(start,route)
    save()
    if audit['lane']['status']!='shelf_arm_frames_passed':raise RuntimeError('lane')
    audit['sweep']=skills.check_lift_prefix(checker,np.array(fit['pose']),route)
    save()
    hold=guard.hold
    trace=[]
    audit['motion']=trace
    def observe(cmd):
        state=hold.joints_now()
        pos=np.linalg.solve(frame,scene.matrix(target))
        trace.append(dict(joints=state.tolist(),pose=pos.tolist(),held=bool(guard.held()),slip=guard.lift_measurement))
        if not guard.held() or np.max(abs(cmd-state[4:11]))>.025:raise RuntimeError('grasp or arm tracking')
    try:
        for command in np.vstack([route,np.tile(route[-1],(16,1))]):
            guard.step(command,grip)
            observe(command)
        save()
        print('hover verified',trace[-1])
        # Hold the base, release only the torso joint lock within its original travel.
        _,joint=hold.joints['torso_lift_joint']
        joint.set_limits(np.array([[.015,.45]],dtype=np.float32))
        initial=hold.start.copy()
        base=hold.base.pose.sp.to_transformation_matrix()
        for t in np.minimum(1,np.arange(1,222)/200):
            z=.45-.435*t**3*(10-15*t+6*t*t)
            action=hold.command.copy()
            action[:7]=command
            action[7]=grip
            action[10]=z
            guard.guard_commands+=1
            hold.env.step(action)
            hold.samples+=1
            observe(command)
            now=hold.joints_now()
            if np.max(abs(now[:3]-initial[:3]))>.00025 or np.max(abs(hold.base.pose.sp.to_transformation_matrix()-base))>.00025:
                raise RuntimeError('base drift')
            if abs(now[3]-z)>.02:raise RuntimeError('lift tracking')
            if max(np.linalg.norm(scene.matrix(item)[:3,3]-origin) for item,origin in guard.origins)>.0015:
                raise RuntimeError('neighbor moved')
        print('low hover',trace[-1])
        report['status']='low_hover_no_release'
    except Exception as exc:
        audit['error']=str(exc)
        raise
    finally:save()
skills.return_to_slot=basket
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
