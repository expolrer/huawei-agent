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
 rprods={}
 def camera(path,eye,look,lens):
  cam=G.Camera.Define(s,path)
  view=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*look),Gf.Vec3d(0,0,1))
  cam.AddTransformOp().Set(view.GetInverse())
  cam.CreateFocalLengthAttr(lens);cam.CreateHorizontalApertureAttr(36.);cam.CreateVerticalApertureAttr(20.25);cam.CreateClippingRangeAttr(Gf.Vec2f(.01,15.))
  return path
 def photo(tag,path,w=1280,h=720):
  sync()
  prod=rep.create.render_product(path,(w,h),name='Check_'+tag)
  an=rep.AnnotatorRegistry.get_annotator("rgb",device='cpu',do_array_copy=False)
  an.attach([prod.path])
  for _ in range(5):rep.orchestrator.step(rt_subframes=8,pause_timeline=True,delta_time=0.,wait_for_render=True)
  rgb=np.asarray(an.get_data())[:,:,:3].copy()
  print('image',tag,rgb.shape,rgb.mean(),rgb.std(),flush=True)
  assert cv2.imwrite(str(out/(tag+'.jpg')),rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96])
  an.detach([prod.path]);prod.destroy()
 ixsort=[list(objs.paths).index('/World/Stock/sku_%03d'%i) for i in range(108)]
 mass=arr(objs.get_masses()).reshape(-1)[ixsort]
 expect_mass=np.array([o['mass'] for o in mf['items']])
 print('mass in PhysX',mass[:12],mass.sum(),flush=True)
 assert np.max(abs(mass-expect_mass))<.00001
 xyz0=np.array([o["xyz"] for o in mf['items']])
 start=poses()[ixsort];samples=[start]
 for count in range(100):
  sim.step(steps=24);sync();samples.append(poses()[ixsort])
 p=np.array(samples);xy=np.linalg.norm(p[:,:,:2]-xyz0[:,:2],axis=2)*1000
 tilt=np.degrees(2*np.arcsin(np.clip(np.linalg.norm(p[:,:,4:6],axis=2),0,1)))
 dz=(p[:,:,2]-xyz0[:,2]+.002)*1000
 assert np.isfinite(p).all()
 msk=np.array([i//3%4>=0 for i in range(108)])
 log={'mass_kg':float(expect_mass.sum()),'settle_s':490/240,'monitor_s':10,'hz':240,'sample_s':0.1}
 for name,mask in [('all',np.ones(108,bool)),('glass',np.array([r['category']=='glass' for r in mf['items']]))]:
  log[name]=dict(count=int(mask.sum()),max_xy_mm=float(xy[:,mask].max()),max_tilt_deg=float(tilt[:,mask].max()),max_z_error_mm=float(abs(dz[:,mask]).max()),max_drift_mm=float(np.linalg.norm(p[:,mask,:3]-start[mask,:3],axis=2).max()*1000),outliers=np.where(np.any((tilt>1)|(abs(dz)>3)|(xy>3),axis=0)&mask)[0].tolist())
 print('stock-stability',log,flush=True)
 assert not log['all']['outliers'],log['all']
 log['per_item']=[dict(id=i,name=o['sku'],xy_mm=float(xy[:,i].max()),tilt_deg=float(tilt[:,i].max()),z_error_mm=float(abs(dz[:,i]).max())) for i,o in enumerate(mf["items"])]
 (out/'stability.json').write_text(json.dumps(log,indent=2))
 np.savez_compressed(out/'monitor.npz',poses=p)
 photo('full',camera('/World/Envelope',(-1.65,-1.65,.96),(.22,0,.372),22.),1600,1000)
 G.Imageable(s.GetPrimAtPath(rb)).MakeInvisible()
 photo('lineup',camera('/World/DrinkLine',(-.154,.723,.376),(.49,.723,.320),28.1),1536,864)
 photo('aisle',camera('/World/Row',(-1.30,-.08,.88),(.49,-.05,.74),23.),1792,1008)
 cam=G.Camera.Define(s,'/World/InventoryCam')
 view=cam.AddTransformOp()
 cam.CreateFocalLengthAttr(35.);cam.CreateHorizontalApertureAttr(24.);cam.CreateVerticalApertureAttr(30.);cam.CreateClippingRangeAttr(Gf.Vec2f(.005,5.))
 prod=rep.create.render_product('/World/InventoryCam',(640,800),name='Stock')
 an=rep.AnnotatorRegistry.get_annotator("rgb",device='cpu',do_array_copy=False)
 an.attach([prod.path])
 for k in range(36):
  o=mf['items'][3*k]
  x,y,z=o['xyz'];z-=.002;h=o['bounds'][1][2]
  eye=(x-1.415*h,y-.045*h,z+.675*h)
  look=(x,y,z+.49*h)
  view.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*look),Gf.Vec3d(0,0,1)).GetInverse())
  for _ in range(3):rep.orchestrator.step(rt_subframes=4,pause_timeline=True,delta_time=0.,wait_for_render=True)
  rgb=np.asarray(an.get_data())[:,:,:3].copy()
  assert cv2.imwrite(str(out/('%02d.jpg'%k)),rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,94])
  print('stock-photo',k,rgb.mean(),rgb.std(),flush=True)
 an.detach([prod.path]);prod.destroy()
 print('FINISHED',flush=True)
 tl.stop();tl.commit()
except BaseException:
 traceback.print_exc()
 sys.stdout.flush();sys.stderr.flush()
 os._exit(1)
app.close()

