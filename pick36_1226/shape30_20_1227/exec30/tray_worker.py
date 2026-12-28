"""OpenNero full shelf. Isolated world replicas and direct CUDA tensor pipeline."""
import sys, os, time, traceback, json, hashlib, math, re
from pathlib import Path
here=Path(__file__).resolve().parents[2]
home=here.parent
work=home/'work'
sys.path[:0]=[str(here),str(home),str(work)]
os.chdir(work)
card=int(os.environ['CARD']);assert card==2
N=int(sys.argv[1])
mode=sys.argv[2]
run=here/sys.argv[3]
run.mkdir(exist_ok=True,parents=True)
extra=sys.argv[4:]
sys.argv[:]=sys.argv[:1]
from gate96 import gate
assert gate('r88a')==json.loads((home/'checks/r88a/passed.json').read_text())
from isaacsim import SimulationApp
app=SimulationApp(dict(extra_args=["--/app/fastShutdown=true","--/plugins/carb.tasking.plugin/threadCount=3","--/plugins/omni.tbb.globalcontrol/maxThreadCount=3","--/persistent/isaac/asset_root/timeout=10"],headless=True,active_gpu=card,physics_gpu=0,multi_gpu=False,fast_shutdown=True,width=640,height=480,disable_viewport_updates=True,renderer='RealTimePathTracing',denoiser=True))
try:
 import torch,numpy as np,cv2
 import omni.timeline,omni.usd,omni.physx,omni.replicator.core as rep,omni.physics.tensors as tensors
 from isaacsim.core.simulation_manager import SimulationManager as sim
 from pxr import Usd,UsdGeom as G,Gf,UsdPhysics as U,PhysxSchema as X,PhysicsSchemaTools as PT
 from sim.asset_spec import DofMap,DOF_NAMES,READY_Q16
 from path96 import BASE_X,DY,Rot,rx,rz,fk
 torch.set_num_threads(1)
 assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name(0)
 rep.orchestrator.set_capture_on_play(False)
 source=work/'portable/hybrid/yam108.usda'
 stagepath=run/f'stage{card}_{os.getpid()}.usda'
 st=Usd.Stage.CreateNew(str(stagepath))
 G.SetStageUpAxis(st,G.Tokens.z);G.SetStageMetersPerUnit(st,1.0)
 world=G.Xform.Define(st,'/World');st.SetDefaultPrim(world.GetPrim())
 scene=U.Scene.Define(st,'/World/Physics')
 scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr().Set(9.81)
 api=X.PhysxSceneAPI.Apply(scene.GetPrim())
 api.CreateGpuTotalAggregatePairsCapacityAttr(65536)
 api.CreateGpuFoundLostAggregatePairsCapacityAttr(65536);api.CreateGpuFoundLostPairsCapacityAttr(2097152)
 api.CreateTimeStepsPerSecondAttr(240);api.CreateEnableGPUDynamicsAttr(True)
 api.CreateBroadphaseTypeAttr('GPU');api.CreateSolverTypeAttr('TGS')
 offsets=np.array([[8.*((e%5)-2),8.*((e//5)-2),0.] for e in range(N)],np.float32)
 paths=[f'/World/E{e:02}' for e in range(N)]
 for e,path in enumerate(paths):
  prim=G.Xform.Define(st,path);prim.GetPrim().GetReferences().AddReference(str(source),'/World')
  prim.AddTranslateOp().Set(Gf.Vec3d(*offsets[e].tolist()))
  st.OverridePrim(path+'/Physics').SetActive(False)
  if e:
   for light in ['Ambient','Key']:st.OverridePrim(path+'/'+light).SetActive(False)
  # Side-loading receiving tray. A collision body, independent of the arm and the stock.
  box=G.Cube.Define(st,path+'/Receiver')
  box.CreateSizeAttr(1.0)
  box.AddTranslateOp().Set(Gf.Vec3d(.300,3.10,.212))
  box.AddScaleOp().Set(Gf.Vec3f(.162,.210,.014))
  box.CreateDisplayColorAttr([Gf.Vec3f(.04,.32,.36)])
  U.CollisionAPI.Apply(box.GetPrim())
  drive_tray=U.RigidBodyAPI.Apply(box.GetPrim())
  drive_tray.CreateKinematicEnabledAttr().Set(True)
  U.MassAPI.Apply(box.GetPrim()).CreateMassAttr().Set(1.)
  rb=st.GetPrimAtPath(path+'/dual_nero')
  for link in Usd.PrimRange(rb):
   if link.HasAPI(U.RigidBodyAPI) and link.GetName().startswith(('left_','right_')):
    X.PhysxContactReportAPI.Apply(link).CreateThresholdAttr().Set(0)
 assert not st.GetCompositionErrors()
 st.GetRootLayer().Save()
 del st,prim,world,api,scene,rb,link
 ctx=omni.usd.get_context()
 assert ctx.open_stage(str(stagepath))
 while ctx.get_stage_loading_status()[2]:app.update()
 s=ctx.get_stage()
 sim.setup_simulation(dt=1/240,device='cuda:0')
 print('STAGE',N,torch.cuda.get_device_name(0),sim.get_device(),flush=True)
 tl=omni.timeline.get_timeline_interface();tl.set_auto_update(False)
 ph=omni.physx.get_physx_simulation_interface()
 report_n=0
 def probe_contact(headers,data):
  global report_n
  report_n+=len(headers)
 sub=None
 tl.play();tl.commit()
 sim.initialize_physics()
 sv=tensors.create_simulation_view('torch',stage_id=ctx.get_stage_id())
 sv.set_subspace_roots('/')
 tray=sv.create_rigid_body_view('/World/E*/Receiver')
 assert tray.count==N and tray.prim_paths==[p+'/Receiver' for p in paths]
 arm=sv.create_articulation_view('/World/E*/dual_nero/cart')
 objs=sv.create_rigid_body_view('/World/E*/Stock/sku_*')
 print('VIEWS',arm.count,objs.count,arm.prim_paths,objs.prim_paths[:2],arm.get_dof_positions().device)
 assert arm.count==N and objs.count==N*108 and arm.get_dof_positions().is_cuda
 names=list(arm.shared_metatype.dof_names);links=list(arm.shared_metatype.link_names)
 print('LINKS',links,names)
 assert arm.prim_paths==[p+'/dual_nero/cart' for p in paths]
 old=[n for n in names if n in DOF_NAMES];mapper=DofMap(old)
 ix=[names.index(n) for n in old];lift=names.index('lift')
 def target(q,lv):
  t=np.zeros(len(names),np.float32);t[ix]=mapper.to_dofs(q);t[lift]=lv;return t
 def cuda(x,dtype=torch.float32):return torch.as_tensor(x,dtype=dtype,device='cuda')
 def arr(x):return x.detach().cpu().numpy().copy()
 ai=torch.arange(N,device='cuda',dtype=torch.int32)
 oi=torch.arange(N*108,device='cuda',dtype=torch.int32)
 order=[objs.prim_paths.index(p+'/Stock/sku_%03d'%i) for p in paths for i in range(108)]
 pick=cuda(order,torch.long)
 inv=torch.argsort(pick)
 offs=cuda(offsets)
 def stock():
  o=objs.get_transforms()[pick].view(N,108,7)
  o[:,:,:3]-=offs[:,None]
  return o
 def setstock(o):
  a=o.clone();a[:,:,:3]+=offs[:,None]
  objs.set_transforms(a.reshape(-1,7)[inv],oi);objs.set_velocities(cuda(np.zeros((N*108,6),np.float32)),oi)
 def setarm(ys,lvs):
  t=cuda(np.stack([target(READY_Q16,lv) for lv in lvs]))
  root=cuda([[BASE_X,y-DY,-.605,0.,0.,0.,1.] for y in ys]);root[:,:3]+=offs
  arm.set_root_transforms(root,ai);arm.set_root_velocities(torch.zeros_like(root[:,:6]).contiguous(),ai)
  arm.set_dof_positions(t,ai);arm.set_dof_velocities(torch.zeros_like(t),ai);arm.set_dof_position_targets(t,ai)
  return root,t
 items=json.load(open('portable/yam108/manifest.json'))['items']
 ref=json.load(open('out/station_r88a/stations.json'))
 setarm([0.]*N,[0.]*N)
 t0=time.time();sim.step(steps=60 if mode=='raw' else 490)
 start=stock()
 print('SETTLED',time.time()-t0,report_n,arr(start[:,0]),arr(arm.get_root_transforms()))
 print('GPU_CONF',s.GetPrimAtPath('/World/Physics').GetAttribute('physxScene:enableGPUDynamics').Get(),str(arm.get_dof_positions().device))
 if mode=='probe':
  print('TIP',arr(arm.get_link_transforms()[0,links.index('left_link1')]))
  print('DONE')
 else:
  task=here/({'check':'cycle.py','raw':'raw.py'}.get(mode,'main88.py'))
  exec(compile(task.read_text(),str(task),'exec'),globals())
 tl.stop();tl.commit()
except BaseException:
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
if mode=='train':
 sys.stdout.flush();sys.stderr.flush()
 app.close()
else:app.close()
