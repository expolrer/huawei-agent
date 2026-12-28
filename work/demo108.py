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
 from pxr import Sdf
 from fluid108 import update,Slosh
 from math import sin,cos,pi
 s.SetEditTarget(s.GetSessionLayer())
 cfg=json.load(open('portable/yam108/params.json'))
 G.Imageable(s.GetPrimAtPath('/World/dual_nero')).MakeInvisible()
 G.Imageable(s.GetPrimAtPath('/World/Stock')).MakeInvisible()
 G.Imageable(s.GetPrimAtPath('/World/Rack')).MakeInvisible()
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
 wide=cam('Wide',960,832,42.)
 close=cam('Close',800,832,50.)
 def smooth(t):return .5-.5*np.cos(np.pi*np.clip(t,0,1))
 def motion(t):
  deg=(40*smooth((t-.05)/.58)-55*smooth((t-.73)/.63)+100*smooth((t-1.50)/.94)-85*smooth((t-2.90)/.77))
  return deg
 stats=[]
 probe=len(sys.argv)>2
 for idx,tag in enumerate(['item02','sapporo','item27']):
  par=cfg[tag];h=par['h']
  path='/World/Test'+str(idx)
  x=G.Xform.Define(s,path);p=x.GetPrim()
  p.GetReferences().AddReference(str(root/'portable/yam108'/(tag+'.usdc')))
  xform=x.MakeMatrixXform()
  sl=Slosh(par)
  for j in range(120):
   t=j/30.
   theta=motion(t)
   rot=(R.from_euler('x',theta,degrees=True)*R.from_euler('z',par['yaw'],degrees=True)).as_matrix()
   mid=np.array([.28,.01,.77])
   zz=rot[:,2];pos=mid-.50*h*zz
   f=.024*(np.sin(7.5*(t-.15)))*np.exp(-((t-.65)/.65)**2)
   pos[1]+=f
   n=sl.step(pos,rot,1./30)
   if probe and j not in (0,19,40,63,74,100,119):continue
   vol=update(s,path,par,n) if j else par["nominal_ml"]*1.e-6
   mat=np.eye(4);mat[:3,:3]=rot.T;mat[3,:3]=pos
   with Sdf.ChangeBlock():
    xform.Set(Gf.Matrix4d(mat))
    whole=pos+.5*h*zz;detail=pos+h*(.835-.18*smooth((theta-65)/20))*zz
    aim(wide,whole+np.array([-1.78*h,-.06*h,.115*h]),whole)
    aim(close,detail+np.array([-.659*h,-.03*h,.065*h]),detail)
   i=idx*120+j
   if j==0:
    for _ in range(4):rep.orchestrator.step(rt_subframes=6,pause_timeline=True,delta_time=0.,wait_for_render=True)
   rep.orchestrator.step(rt_subframes=8 if probe else 4,pause_timeline=True,delta_time=0.,wait_for_render=True)
   for key,camvar in [('whole',wide),('neck',close)]:
    rgb=np.asarray(camvar[2].get_data())[:,:,:3].copy()
    assert cv2.imwrite(str(out/(key+'%04d.jpg'%i)),rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,97])
   stats.append([i,tag,theta,n.tolist(),vol*1.e6])
   if j%30==0:print('demo',i,theta,vol*1.e6,flush=True)
  x.MakeInvisible()
 (out/'render.json').write_text(json.dumps(stats))
 for op,prod,an in (wide,close):an.detach([prod.path]);prod.destroy()
 print('FINISHED',flush=True)
except BaseException:
 traceback.print_exc()
 sys.stdout.flush();sys.stderr.flush()
 os._exit(1)
app.close()
