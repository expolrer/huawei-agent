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
 from pxr import Sdf
 from fluid108 import update,Slosh
 from math import sin,cos,pi
 s.SetEditTarget(s.GetSessionLayer())
 cfg=json.load(open('portable/yam108/params.json'))
 G.Imageable(s.GetPrimAtPath('/World/dual_nero')).MakeInvisible()
 def cam(name,w,h,focal):
  c=G.Camera.Define(s,'/World/'+name)
  op=c.AddTransformOp()
  c.CreateHorizontalApertureAttr(36.);c.CreateVerticalApertureAttr(36.*h/w)
  c.CreateFocalLengthAttr(focal);c.CreateClippingRangeAttr(Gf.Vec2f(.012,20.))
  prod=rep.create.render_product(str(c.GetPath()),(w,h),name=name+'View')
  an=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu',do_array_copy=False)
  an.attach([prod.path])
  return (op,prod,an)
 def aim(c,eye,target,up=(0,0,1)):
  c[0].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(*up)).GetInverse())
 import subprocess
 cam1=cam('Push',1536,864,32.5);op,prod,an=cam1
 aim(cam1,(.024,.717,.733),(.49,.72,.686))
 a=np.load(root/'out/yam_push/impulse.npz')
 test=json.load(open('out/yam_push/test.json'));tgt=test['pushed']
 path=lambda i:'/World/Stock/sku_%03d'%i
 prev=None
 for j,(row,n) in enumerate(zip(a['poses'],a['normal'])):
  if j or np.linalg.norm(n-[0,0,1])>.0001:update(s,path(tgt),cfg[test['sku']],n)
  moved=np.arange(108) if prev is None else np.flatnonzero(abs(row-prev).max(1)>1.e-8)
  with Sdf.ChangeBlock():
   for i in moved:
    p=s.GetPrimAtPath(path(i))
    p.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*map(float,row[i,:3])))
    p.GetAttribute('xformOp:orient').Set(Gf.Quatf(*map(float,row[i,3:])))
  prev=row
  if not j:
   for _ in range(3):rep.orchestrator.step(rt_subframes=6,pause_timeline=True,delta_time=0.,wait_for_render=True)
  rep.orchestrator.step(rt_subframes=5,pause_timeline=True,delta_time=0.,wait_for_render=True)
  rgb=np.asarray(an.get_data())[:,:,:3].copy()
  assert cv2.imwrite(str(out/('%04d.jpg'%j)),rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,97])
  if j%30==0:print('push',j,flush=True)
 an.detach([prod.path]);prod.destroy()
 subprocess.run(['ffmpeg','-v','error','-nostdin','-y','-threads','3','-framerate','15','-i',str(out/'%04d.jpg'),'-vf','tpad=start_mode=clone:start_duration=0.4:stop_mode=clone:stop_duration=0.4,format=yuv420p','-c:v','libx264','-crf','15','-threads','6','-movflags','+faststart','YAM108_push_025x.mp4'],check=True)
 print('FINISHED',flush=True)
except BaseException:
 traceback.print_exc()
 sys.stdout.flush();sys.stderr.flush()
 os._exit(1)
app.close()
