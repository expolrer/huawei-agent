import os,sys,traceback,time,json
from pathlib import Path
root=Path.cwd();sys.path.insert(0,str(root))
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
 links=[side+'_'+n for side in ('left','right') for n in ['link'+str(i) for i in range(1,8)]+['gripper_base','gripper_link1','gripper_link2']]
 sense=[RigidPrim(rb+'/'+n) for n in links]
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
 from path96 import BASE_X,DY
 order=[list(objs.paths).index('/World/Stock/sku_%03d'%i) for i in range(108)]
 base_stock=poses()[order]
 measures=[];ref=None
 for k in range(36):
  i=3*k;y=base_stock[i,1];L=mf['items'][i]['level']*.4
  want=np.array([BASE_X,y-DY,-.605])
  a.set_world_poses(positions=want.astype(np.float32)[None,:],orientations=np.array([[1,0,0,0]],np.float32))
  a.set_velocities(np.zeros((1,3),np.float32),np.zeros((1,3),np.float32))
  ct[lift]=L
  a.set_dof_positions(ct);a.set_dof_velocities(ct*0);a.set_dof_position_targets(ct)
  sim.step(steps=144);sync()
  objects=poses()[order]
  J=np.vstack([np.hstack([arr(t)[0] for t in v.get_world_poses()]) for v in sense])
  J[:,:3]-=base_stock[i,:3]
  if ref is None:ref=J.copy()
  err=float(np.linalg.norm(J[:,:3]-ref[:,:3],axis=1).max())
  ang=float(np.degrees((R.from_quat(J[:,[4,5,6,3]])*R.from_quat(ref[:,[4,5,6,3]]).inv()).magnitude()).max())
  b=base();aerr=float(abs(qpos()[ix]-ct[ix]).max())
  drift=float(np.linalg.norm(objects[:,:3]-base_stock[:,:3],axis=1).max())
  row=dict(k=k,base=b.tolist(),origin=base_stock[i,:3].tolist(),joint=mapper.from_dofs(qpos()[ix]).tolist(),links=J.tolist(),lift=float(qpos()[lift]),lift_error=abs(float(qpos()[lift])-L),link_m=err,link_deg=ang,stock_m=drift,base_m=float(np.linalg.norm(b[:3]-want)),q_error=aerr)
  print('STATION',k,{kk:v for kk,v in row.items() if not isinstance(v,list)},flush=True)
  measures.append(row)
 (out/'stations.json').write_text(json.dumps(dict(links=links,positions=measures)))
 assert all(r['link_m']<.003 and r['link_deg']<1 and r['stock_m']<.003 and r['base_m']<.003 and r['lift_error']<.003 and r['q_error']<.015 for r in measures)
 print('FINISHED',flush=True)
 tl.stop();tl.commit()
except BaseException:
 traceback.print_exc()
 sys.stdout.flush();sys.stderr.flush()
 os._exit(1)
app.close()
