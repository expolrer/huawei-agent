import os,sys,traceback,time,json
from pathlib import Path
root=Path.cwd()
out=root/'out'/sys.argv[1];out.mkdir()
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,active_gpu=0,physics_gpu=0,multi_gpu=False,fast_shutdown=True,width=960,height=540,disable_viewport_updates=True,renderer='RealTimePathTracing',denoiser=True))
try:
 import omni.timeline,omni.usd,omni.physx,omni.replicator.core as rep
 from isaacsim.core.simulation_manager import SimulationManager as sim
 from isaacsim.core.experimental.prims import Articulation,RigidPrim
 from pxr import Usd,UsdGeom as G,Gf,UsdPhysics as U
 import numpy as np
 import cv2
 from sim.asset_spec import DofMap,DOF_NAMES,READY_Q16
 from scipy.spatial.transform import Rotation as R
 rep.orchestrator.set_capture_on_play(False)
 import carb
 settings=carb.settings.get_settings()
 settings.set('/rtx/translucency/enabled',True)
 settings.set('/rtx/translucency/maxRefractionBounces',8)
 settings.set('/rtx/translucency/reflectionCutoff',.01)
 settings.set('/rtx/translucency/fractionalCutoutOpacity',True)
 ctx=omni.usd.get_context()
 print('load stage',flush=True)
 assert ctx.open_stage(str(root/'portable/hybrid/yam108.usda'))
 while ctx.get_stage_loading_status()[2]:app.update()
 s=ctx.get_stage()
 s.GetPrimAtPath('/World/Physics').GetAttribute('physxScene:timeStepsPerSecond').Set(240)
 print('opened',len(list(s.Traverse())),flush=True)
 sim.setup_simulation(dt=1/240,device='cpu')
 rb='/World/dual_nero'
 a=Articulation(rb+'/cart')
 objs=RigidPrim('/World/Stock/sku_.*')
 tl=omni.timeline.get_timeline_interface();tl.set_auto_update(False);tl.play();tl.commit()
 sim.initialize_physics()
 print('phys ready',a.dof_names,flush=True)
 names=list(a.dof_names)
 old=[n for n in names if n in DOF_NAMES];mapper=DofMap(old)
 ix=[names.index(n) for n in old];lift=names.index('lift')
 ct=np.zeros(len(names),np.float32);ct[ix]=mapper.to_dofs(READY_Q16)
 a.set_dof_positions(ct);a.set_dof_velocities(ct*0);a.set_dof_position_targets(ct)
 a.set_world_poses(positions=np.array([[0,0,-.605]],np.float32),orientations=np.array([[1,0,0,0]],np.float32))
 a.set_velocities(np.zeros((1,3),np.float32),np.zeros((1,3),np.float32))
 ph=omni.physx.get_physx_interface()
 def sync():
  sim.get_physics_simulation_view().update_articulations_kinematic()
  ph.update_transformations(False,True)
 def arr(v):return v.numpy().copy() if hasattr(v,'numpy') else np.array(v)
 def poses():return np.column_stack([arr(t) for t in objs.get_world_poses()])
 def base():return np.hstack([arr(t)[0] for t in a.get_world_poses()])
 def qpos():return arr(a.get_dof_positions())[0]
 print('init',base(),qpos(),poses().shape,flush=True)
 for n in range(10):
  sim.step(steps=2 if n<5 else 96);sync();print('settle',n,base(),qpos()[lift],poses()[0],flush=True)
 mf=json.load(open('portable/yam108/manifest.json'))
 from fluid108 import LiquidController
 cfg=json.load(open('portable/yam108/params.json'))
 ix=[list(objs.paths).index('/World/Stock/sku_%03d'%i) for i in range(108)]
 def ordered():return poses()[ix].copy()
 def update(ctl,a,dt=1/60):
  r=R.from_quat(a[:,[4,5,6,3]]).as_matrix()
  return ctl.advance(a[:,:3].astype(float),r,dt)
 init=poses().copy()
 zero=np.zeros((108,3),np.float32)
 pick=np.arange(0,108,3)
 def force(pick,forces,points):
  objs.apply_forces_and_torques_at_pos(forces=np.array(forces,np.float32),positions=np.array(points,np.float32),indices=[ix[i] for i in pick],local_frame=False)
 # Free-flight single-step impulse to check all 36 masses and pitch inertias in-engine.
 lifted=init[:,:3].copy();lifted[:,2]+=.023
 objs.set_world_poses(lifted,init[:,3:].copy());objs.set_velocities(zero,zero)
 sim.step(steps=1);sync()
 sites=ordered()[pick,:3].copy()
 cfgs=[cfg[mf['items'][i]['sku']] for i in pick]
 rot=R.from_quat(ordered()[pick][:,[4,5,6,3]]).as_matrix()
 sites+=np.einsum('nij,nj->ni',rot,np.asarray([x['com'] for x in cfgs]))
 sites[:,2]+=.04
 J=.05
 force(pick,np.tile([0.,J*240,0.],(36,1)),sites)
 sim.step(steps=1);sync()
 lin,ang=[arr(u)[ix][pick] for u in objs.get_velocities()]
 ref=np.array([J/x['mass'] for x in cfgs]);spin=-J*.04*(rot[:,0,:]**2/np.asarray([x['inertia'] for x in cfgs])).sum(1)
 err=np.max(abs(lin[:,1]/ref-1));err2=np.max(abs(ang[:,0]/spin-1))
 print('impulse',lin[:4,1],ref[:4],ang[:4,0],spin[:4],err,err2,flush=True)
 objs.set_world_poses(init[:,:3].copy(),init[:,3:].copy());objs.set_velocities(zero,zero)
 sim.step(steps=48);sync()
 ctl=LiquidController(s,mf,cfg)
 update(ctl,ordered());update(ctl,ordered())
 track=[];free=[];changes=[]
 # A brief lateral push to a glass bottle on the middle shelf.
 sel=39
 tag=mf['items'][sel]['sku'];pp=cfg[tag]
 point=ordered()[sel,:3].copy();point[2]+=pp['h']*.86
 force([sel],[[0.,-pp['mass']*.30*240.,0.]],[point])
 for k in range(108):
  sim.step(steps=4);sync()
  xyz=ordered()
  changed=update(ctl,xyz)
  track.append(xyz);changes.append(changed)
  free.append(ctl.states[sel].last.copy())
 track=np.array(track);free=np.array(free)
 tilt=np.degrees(2*np.arcsin(np.clip(np.linalg.norm(track[:,:,4:6],axis=-1),0,1)))
 print('pushed',sel,tag,'tilt',tilt[:,sel].max(),tilt[-1,sel],'free',free[:,2].min(),'changes',sum(changes),flush=True)
 np.savez_compressed(out/'impulse.npz',poses=track,normal=free,v=lin,w=ang,expected_vy=ref,expected_wx=spin,changes=changes)
 (out/'test.json').write_text(json.dumps(dict(count=len(pick),impulse_Ns=J,arm_m=.04,linear_rel_max=float(err),angular_rel_max=float(err2),pushed=sel,sku=tag,max_tilt_deg=float(tilt[:,sel].max()),surface_changes=int(sum(changes)),surface_normal_z_min=float(free[:,2].min())),indent=2))
 assert max(err,err2)<.01 and np.all(np.isfinite(track)) and np.isfinite(free).all() and sum(changes)>5
 print('FINISHED',flush=True)
 tl.stop();tl.commit()
except BaseException:
 traceback.print_exc()
 sys.stdout.flush();sys.stderr.flush()
 os._exit(1)
app.close()

