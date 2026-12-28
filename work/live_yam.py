import os,sys,traceback,time,json
from pathlib import Path
root=Path.cwd()
test='test' in sys.argv[1:]
push='push' in sys.argv[1:]
sys.argv[:]=[sys.argv[0]]
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=test,active_gpu=0,physics_gpu=0,multi_gpu=False,fast_shutdown=True,width=1440,height=900,disable_viewport_updates=test,renderer='RealTimePathTracing',denoiser=True))
try:
 import omni.timeline,omni.usd,omni.physx,omni.replicator.core as rep
 from isaacsim.core.simulation_manager import SimulationManager as sim
 from isaacsim.core.experimental.prims import Articulation,RigidPrim
 from pxr import Usd,UsdGeom as G,Gf,UsdPhysics as U
 import numpy as np

 from sim.asset_spec import DofMap,DOF_NAMES,READY_Q16
 from scipy.spatial.transform import Rotation as R
 rep.orchestrator.set_capture_on_play(False)
 import carb
 settings=carb.settings.get_settings()
 settings.set('/rtx/translucency/enabled',True)
 settings.set('/rtx/translucency/maxRefractionBounces',16)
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
 ctl=LiquidController(s,mf,cfg)
 update(ctl,ordered());update(ctl,ordered())
 if not test:
  from isaacsim.core.utils.viewports import set_camera_view
  if push:
   set_camera_view(eye=np.array([-.32,.738,.793]),target=np.array([.49,.738,.686]))
  else:
   set_camera_view(eye=np.array([-2.85,-2.50,1.14]),target=np.array([.2,0,.37]))
  for _ in range(12):app.update()
 sel=39
 frame=0; changes=0; peak=0.
 while app.is_running() and tl.is_playing() and (not test or frame<180):
  then=time.perf_counter()
  if push and frame==60:
   pp=cfg[mf['items'][sel]['sku']]
   point=ordered()[sel,:3].copy();point[2]+=pp['h']*.86
   objs.apply_forces_and_torques_at_pos(forces=np.array([[0.,-pp['mass']*.30*240.,0.]],np.float32),positions=point[None],indices=[ix[sel]],local_frame=False)
  sim.step(steps=4);sync()
  xyz=ordered()
  changes+=update(ctl,xyz)
  peak=max(peak,np.degrees(2*np.arcsin(np.clip(np.linalg.norm(xyz[sel,4:6]),0,1))))
  app.update()
  frame+=1
  if not test:time.sleep(max(0.,1/60-(time.perf_counter()-then)))
 if test:
  assert frame==180 and len(ctl.states)==mf['dynamic_liquids'] and xyz.shape==(108,7) and np.isfinite(xyz).all()
  if push:assert peak>10 and changes>5
  print('PASS',frame,len(ctl.states),peak,changes,flush=True)
 tl.stop();tl.commit()
except BaseException:
 traceback.print_exc()
 sys.stdout.flush();sys.stderr.flush()
 os._exit(1)
app.close()
