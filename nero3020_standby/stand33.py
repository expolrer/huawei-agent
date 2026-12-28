"""88 fallback • Full-shelf skill trials using fixed vision weights. No training or optimizer."""
import sys,os,traceback,time,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root))
run=sys.argv[1]
os.chdir(root/'work')
sys.path.insert(0,str(Path.cwd()))
from gate96 import gate
cert=gate(run)
assert cert==json.loads((root/'checks'/run/'passed.json').read_text())
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,active_gpu=2,physics_gpu=0,multi_gpu=False,fast_shutdown=True,width=640,height=480,disable_viewport_updates=True,renderer='RealTimePathTracing',denoiser=True))
try:
 import omni.timeline,omni.usd,omni.physx,omni.replicator.core as rep
 from isaacsim.core.simulation_manager import SimulationManager as sim
 from isaacsim.core.experimental.prims import Articulation,RigidPrim
 from pxr import Usd,UsdGeom as G,Gf,UsdPhysics as U,PhysxSchema,PhysicsSchemaTools
 import numpy as np,cv2,torch
 from sim.asset_spec import DofMap,DOF_NAMES,READY_Q16
 sys.path.insert(0,str(root/'nero3020_standby/vsolve33'))
 from skill_path96 import BASE_X,DY,Rot,rx,rz,skill,fk


 torch.set_num_threads(2)
 torch.manual_seed(262612)
 device='cuda' if torch.cuda.is_available() else 'cpu'
 print('INFERENCE_DEVICE',device,torch.__version__,flush=True)
 rep.orchestrator.set_capture_on_play(False)
 ctx=omni.usd.get_context()
 assert ctx.open_stage(str(Path('portable/hybrid/yam108.usda').resolve()))
 while ctx.get_stage_loading_status()[2]:app.update()
 s=ctx.get_stage()
 rb='/World/dual_nero'
 for prim in Usd.PrimRange(s.GetPrimAtPath(rb)):
  if prim.HasAPI(U.RigidBodyAPI) and ('left_' in prim.GetName() or 'right_' in prim.GetName()):
   PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0)
 s.GetPrimAtPath('/World/Physics').GetAttribute('physxScene:timeStepsPerSecond').Set(240)
 hits=set()
 peak=[0.];instant=[0.]
 contact_errors=[]
 def contact(headers,data):
  forces={}
  for hd in headers:
   if not hd.num_contact_data:continue
   l,r=[str(PhysicsSchemaTools.intToSdfPath(t)) for t in (hd.actor0,hd.actor1)]
   if not l.startswith(rb):l,r=r,l
   if not r:r='/World/Rack/static'
   if l.startswith(rb) and 'gripper_link' in l:
    imp=0.
    for j in range(hd.contact_data_offset,hd.contact_data_offset+hd.num_contact_data):
     imp+=float(np.linalg.norm(np.asarray(data[j].impulse)))
    forces[l]=forces.get(l,0.)+240.*imp
    peak[0]=max(peak[0],forces[l]);instant[0]=max(instant[0],forces[l])
   if l.startswith(rb) and (r.startswith('/World/Stock/') or r.startswith('/World/Rack') or r.startswith('/World/Floor') or r.startswith('/World/Twin') or r.startswith(rb)):
    hits.add((l,r))
 def safecontact(headers,data):
  try:contact(headers,data)
  except Exception as exc:contact_errors.append(str(exc))
 sub=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(safecontact)
 sim.setup_simulation(dt=1/240,device='cpu')
 robot=Articulation(rb+'/cart')
 stock=RigidPrim('/World/Stock/sku_.*')
 tl=omni.timeline.get_timeline_interface();tl.set_auto_update(False);tl.play();tl.commit()
 sim.initialize_physics()
 ph=omni.physx.get_physx_interface()
 names=list(robot.dof_names)
 old=[n for n in names if n in DOF_NAMES];mapper=DofMap(old)
 ix=[names.index(n) for n in old];lift=names.index('lift')
 order=[list(stock.paths).index('/World/Stock/sku_%03d'%i) for i in range(108)]
 def target(q,lv):
  t=np.zeros(len(names),np.float32);t[ix]=mapper.to_dofs(q);t[lift]=lv;return t
 def array(t):return t.numpy().copy() if hasattr(t,'numpy') else np.asarray(t).copy()
 def read():return np.column_stack([array(t) for t in stock.get_world_poses()])[order]
 def poseArm():return mapper.from_dofs(array(robot.get_dof_positions())[0,ix])
 def sync():
  sim.get_physics_simulation_view().update_articulations_kinematic()
  ph.update_transformations(False,True)
 def reset_robot(y,lv):
  v=target(READY_Q16,lv)
  robot.set_world_poses(positions=np.array([[BASE_X,y-DY,-.605]],np.float32),orientations=np.array([[1,0,0,0]],np.float32))
  robot.set_velocities(np.zeros((1,3),np.float32),np.zeros((1,3),np.float32))
  robot.set_dof_positions(v);robot.set_dof_velocities(v*0);robot.set_dof_position_targets(v)
 reset_robot(0.,0.)
 sim.step(steps=490);sync()
 items=json.load(open('portable/yam108/manifest.json'))['items']
 starts=read();zero=np.zeros((108,3),np.float32)
 assert starts.shape==(108,7) and np.max(abs(starts[:,:2]-np.array([o['xyz'][:2] for o in items])))<.003
 cam=G.Camera.Define(s,'/World/RL96BoardCam')
 view=cam.AddTransformOp()
 cam.CreateFocalLengthAttr(27.);cam.CreateHorizontalApertureAttr(36.);cam.CreateVerticalApertureAttr(27.);cam.CreateClippingRangeAttr(Gf.Vec2f(.008,5.))
 prod=rep.create.render_product('/World/RL96BoardCam',(256,192),name='Observation')
 an=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu',do_array_copy=False)
 an.attach([prod.path])

 out=root/'nero3020_standby'
 assert cert['version']=='6b12e864d1b76528bfc19370d42c578031865af4e1f50ea9af1906ef8682dfc9'
 def guard():
  for name in ('PAUSE','MIGRATING','BUILDING','nero3020_standby/STOP'):
   if (root/name).exists():raise InterruptedError(name)
 def initial(k,idx,stage_seed=0):
  # The reset is confined to the scene builder. Perception receives only camera arrays and shelf level.
  y=items[3*k]['xyz'][1];lv=.4*items[3*k]['level'];z=.18+lv
  lo,hi=np.asarray(items[3*k]['bounds'])
  rng=np.random.default_rng(plan['seed']+idx*19);pose_rng=np.random.default_rng(plan['seed']+idx*19+stage_seed*17011) if stage_seed else rng
  side=int([1,-1][int(rng.integers(2))])*(1 if idx<36 else -1)
  if idx>=36:side=-int([1,-1][int(np.random.default_rng(plan["seed"]+(idx-36)*19).integers(2))])
  sx,sy,h=hi-lo
  broad=k in (10,28,30,31,32) or (k>=33 and plan['mode']=='flat')
  R=rz(pose_rng.uniform(-.038,.038))@rx(-side*np.pi/2)@rz(np.pi*.5 if ((sx<sy) if broad else (sx>sy)) else 0.)
  if stage_seed and k==0:
   R=rz(pose_rng.uniform(-.038,.038))@rx(-side*np.pi/2)@rz(-np.pi*.5+pose_rng.uniform(-.21,.21))
  half=.5*np.abs(R)@(hi-lo)
  if stage_seed and k==0:
   half[2]=np.max(-np.asarray(np.load(planroot/'profiles'/('m%02d.npz'%k))['xyz'])@R[2,:])
  initx=(.427 if plan['mode']!='flat' else .424) if k>=33 else (.455 if k==0 and stage_seed>=1 else .460)
  centre=np.array([initx+pose_rng.uniform(-.002,.002),y+pose_rng.uniform(-.004,.004),z+(.002 if not stage_seed else .00030)+half[2]])
  positions=starts.copy()
  positions[3*k]=np.r_[centre-R@((hi+lo)/2),Rot.from_matrix(R).as_quat()[[3,0,1,2]]]
  return y,lv,positions,side
 def place(k,idx,trial):
  y,lv,positions,side=initial(k,idx,trial)
  raw=positions[np.argsort(order)]
  reset_robot(y,lv)
  stock.set_world_poses(raw[:,:3].copy(),raw[:,3:].copy());stock.set_velocities(zero,zero)
  hits.clear();peak[0]=0
  sim.step(steps=200);sync()
  # Wait for residual rolling in the physics scene before acquiring images.
  prev=read()[3*k].copy();duration=200
  for _ in range(24):
   sim.step(steps=48);sync();duration+=48
   cur=read()[3*k].copy()
   if np.linalg.norm(cur[:3]-prev[:3])<.00035 and abs(cur[3:]@prev[3:])>.99995:break
   if cur[2]<lv+.18-.08:break
   prev=cur
  return y,lv,side,duration
 def tilt(a):
  return np.degrees(np.arccos(np.clip(1-2*(a[...,4]**2+a[...,5]**2),-1.,1.)))

 planroot=root/'nero3020_standby/vsolve33'
 sys.path.insert(0,str(planroot))
 import contextlib
 @contextlib.contextmanager
 def at(p):
  old=Path.cwd()
  try:
   os.chdir(p)
   yield
  finally:os.chdir(old)
 with at(planroot):import solve10
 dep=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane',device='cpu',do_array_copy=True)
 dep.attach([prod.path])
 def image(y,Z,dy,dz,held=False):
  M=Gf.Matrix4d().SetLookAt(Gf.Vec3d(.151,y+dy,Z+dz),Gf.Vec3d(.46,y,Z+.042),Gf.Vec3d(0,0,1))
  if held:
   M=Gf.Matrix4d().SetLookAt(Gf.Vec3d(.195,y+dy,Z+dz),Gf.Vec3d(.386,y,Z+.183),Gf.Vec3d(0,0,1))
  view.Set(M.GetInverse());sync()
  for _ in range(2):
   rep.orchestrator.step(rt_subframes=3,pause_timeline=False,delta_time=0.,wait_for_render=True)
  if not tl.is_playing():tl.play();tl.commit()
  rgb=np.asarray(an.get_data())[:,:,:3].copy()
  z=np.asarray(dep.get_data()).reshape(192,256).copy()
  assert rgb.shape==(192,256,3) and rgb.std()>3 and ((z>0)&(z<2)).sum()>1000
  T=np.array(M.GetInverse()).T.copy();T[1,3]-=y;T[2,3]-=Z
  return rgb,np.round(np.where((z>0)&(z<2),z,0)*10000).astype('uint16'),T
 name=os.environ.get('TEST_ID','physical01')
 commands=root/'nero3020_standby'/(name+'.json')
 plan=json.loads(commands.read_text())
 assert plan['scene']==cert['version']
 out=root/'nero3020_standby'/name;out.mkdir(exist_ok=True)
 design=dict(scene=plan['scene'],plan=hashlib.sha256(commands.read_bytes()).hexdigest(),code=plan['code'],worker=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 if not (out/'profiles').exists():(out/'profiles').symlink_to(planroot/'profiles',target_is_directory=True)
 if (out/'design.json').exists():assert json.load(open(out/'design.json'))==design
 else:(out/'design.json').write_text(json.dumps(design))
 views=out/'views';views.mkdir(exist_ok=True)
 (out/'checks').mkdir(exist_ok=True)
 for f,h in plan['code'].items():assert hashlib.sha256((planroot/f).read_bytes()).hexdigest()==h
 assert solve10.ground.scene==cert['version']
 def execute(cmd):
  idx,k=cmd['idx'],cmd['sku']
  assert k==idx%36
  i=3*k;o=items[i]
  invalid_positions=[]
  for trial in range(4):
   y,lv,direction,settle_steps=place(k,idx,trial)
   saved=read().copy()
   if 68<tilt(saved[i])<112 and saved[i,2]>=.18+lv-.01:break
   invalid_positions.append(dict(pre_grasp_trial=trial,base=saved[i,:3].tolist(),tilt=float(tilt(saved[i]))))
  rgb,z,T=map(np.stack,zip(*[image(y,.18+lv,dy,dz) for dy,dz in (((-.068,.17),(.087,.226),(-.231,.123),(.231,.123)) if k==18 else ((-.068,.17),(.087,.226)))]))
  if contact_errors:raise RuntimeError(contact_errors[0])
  dst=views/f'v{idx:03}.npz'
  np.savez_compressed(dst,sku=k,rgb=rgb,z=z,T=T,scene=cert['version'])
  with at(out):cmd=solve10.infer(idx,dst,plan['recipe'])
  if cmd.get('status')=='ambiguous':
   # Acquire the two end faces without moving the robot or resetting the scene.
   (out/'checks'/f'first{idx:03}.json').write_text(json.dumps(cmd,allow_nan=False))
   rgb1,z1,T1=map(np.stack,zip(*[image(y,.18+lv,dy,dz) for dy,dz in ((-.305,.134),(.305,.134))]))
   np.savez_compressed(dst,sku=k,rgb=np.vstack([rgb,rgb1]),z=np.vstack([z,z1]),T=np.vstack([T,T1]),scene=cert['version'])
   with at(out):cmd=solve10.infer(idx,dst,plan['recipe'])
  assert cmd['sku']==k and cmd['view']==hashlib.sha256(dst.read_bytes()).hexdigest()
  (out/'checks'/f's{idx:03}.json').write_text(json.dumps(cmd,allow_nan=False))
  np.savez_compressed(out/'checks'/f's{idx:03}.npz',poses=saved,side=direction,level=lv,slot=y)
  fit=cmd.get('fit',{})
  est=fit.get('side')
  row=dict(idx=idx,sku=k,asset=o['sku'],side=direction,estimate=est,match=direction==est,success=False,failure=cmd['status'],grip=False,phase='perception')
  if est is not None:
   ref=Rot.from_quat(saved[i,[4,5,6,3]]).as_matrix()
   point=saved[i,:3]+ref@np.mean(o['bounds'],axis=0)-[0,o['xyz'][1],.18+.4*o['level']]
   row.update(center_mm=float(1000*np.linalg.norm(point-fit['center'])),axis_error=float(np.degrees(np.arccos(np.clip(ref[:,2]@fit['axis'],-1.,1.)))))
  row.update(pre_grasp_invalid=invalid_positions,settle_steps=settle_steps,seed=plan['seed']+idx*19,mode='visual_live',variant=name,init=plan['mode'],tilt0=float(tilt(saved[i])))
  if not 68<row['tilt0']<112 or saved[i,2]<.18+lv-.01:
   row.update(failure='invalid_start',phase='reset')
   return row
  if cmd['status']!='ok':return row
  steps=cmd['steps']
  assert len(steps)>=28 and np.isfinite([v[1] for v in steps]).all()
  assert all(0<=v[2]<=.1 and v[3]>0 for v in steps)
  Z=.18+lv
  sx,sy,h=np.ptp(o['bounds'],axis=0)
  u=np.array(fit['center']);reset_tries=trial+1;seed=plan["seed"]+idx*19;mode='visual_live';variant=name
  broad=k in (10,28,30,31,32) or (k>=33 and plan['mode']=='flat')
  mouth=[];wrist=[]
  state=read();origin=state[i,:3].copy()
  start_tilt=float(tilt(state[i]))
  row.update(start_error_m=float(np.linalg.norm(state[i,:3]-saved[i,:3])))
  goal=np.array([.491,y,Z])
  non=np.arange(108)!=i
  hits.clear();peak[0]=0.;worst_cart=0.
  trace=[];jtrace=[];ctrace=[];phase='reset';gripped=False;touch=False;maxup=0.;maxlift=0.;drift=0.;maxangle=0.;nearest=.5;bad='';contacts=set()
  itempath='/World/Stock/sku_%03d'%i
  current=READY_Q16.copy()
  if row['start_error_m']>.002:bad='start_changed'
  if not 68<start_tilt<112 or origin[2]<Z-.01:bad='invalid_start'
  force_guard=plan["recipe"].get(str(k)+'/'+str(est),{}).get('force_guard')
  relief=0.;row['relief_mm']=0.;row['phase_force_N']={}
  culprit={}; indexes=np.where(non)[0]
  for knot,(phase_name,q,g,dur,e) in enumerate(steps):
   if bad:break
   phase=phase_name
   nextq=current.copy();nextq[:7]=q;nextq[7]=g
   count=max(4,int(np.ceil(dur*31.5)))
   for j in range(count):
    p0=target(current,lv);span=target(nextq,lv)-p0
    instant[0]=0.
    if force_guard and relief>0.:
     shifted=current.copy()
     shifted[7]+=relief
     p0+=target(shifted,lv)-target(current,lv)
    for micro in range(1,9):
     t=(j+micro/8)/count;alpha=t*t*(3-2*t)
     robot.set_dof_position_targets(p0+alpha*span)
     sim.step(steps=1)
    state=read()
    if not np.isfinite(state).all():raise ValueError('physics not finite')
    if contact_errors:raise RuntimeError(contact_errors[0])
    actual=poseArm()
    if phase in ("place","release","seat_push"):wrist.append(float(np.degrees(np.arccos(np.clip(-fk(actual[:7])[2,0],-1.,1.)))))
    pose=array(robot.get_world_poses()[0])[0]
    ctrace.append(pose-[BASE_X,y-DY,-.605])
    worst_cart=max(worst_cart,float(np.linalg.norm(pose-[BASE_X,y-DY,-.605])))
    if worst_cart>.005:bad='cart_drift'
    if peak[0]>50.:bad='force'
    row['phase_force_N'][phase]=max(row['phase_force_N'].get(phase,0.),instant[0])
    if force_guard:
     if 8<=knot<=12 and instant[0]>force_guard[0]:
      relief=min(force_guard[1],relief+min(.0006,.00008*(instant[0]-force_guard[0])))
     elif knot>=13 or instant[0]<16.:
      relief=max(0.,relief-.00016)
     row['relief_mm']=max(row['relief_mm'],relief*1000)
    if phase in ("place","release","seat_push"):mouth.append(float(tilt(state[i])))
    trace.append(state[i].copy());jtrace.append(actual)
    drift=max(drift,float(np.linalg.norm(state[non,:3]-starts[non,:3],axis=1).max()))
    maxangle=max(maxangle,float(tilt(state[non]).max()))
    tip=fk(actual[:7])[:3,3]+np.array([BASE_X,y-DY,lv])
    a=state[i];axis=Rot.from_quat(a[[4,5,6,3]]).as_matrix()[:,2]
    center=a[:3]+axis*h*.50
    if phase in ('above','descend','align','close'):nearest=min(nearest,np.linalg.norm(tip-center))
    grips=set()
    for link,body in hits:
     contacts.add((link,body))
     if body==itempath and '/left_gripper_link' in link:grips.add(link)
     elif body==itempath:bad='nonfinger'
     elif body.startswith(rb):bad='self_contact'
     else:bad='other_contact'
    hits.clear()
    touch|=bool(grips)
    if len(grips)>=2 and phase in ('close','lift','clear','turn','insert','place'):gripped=True
    if gripped:
     maxup=max(maxup,float(axis[2]))
     maxlift=max(maxlift,float(center[2]-Z-max(sx,sy)/2))
    if drift>.003 or maxangle>1:
     bad='neighbour'
     offsets=state[non,:3]-starts[non,:3]; angles=tilt(state[non]); ii=int(np.argmax(np.maximum(np.linalg.norm(offsets,axis=1)/.003,angles)))
     culprit=dict(body=int(indexes[ii]),xyz_mm=(offsets[ii]*1e3).tolist(),tilt=float(angles[ii]))
    if a[2]<Z-.07:bad='fall'
    if bad:break
   current=nextq
   if knot==21 and not bad and any(key in plan["recipe"].get('servo',{}) for key in (str(k),str(k)+'/'+str(est),'default')):
    # Recheck orientation in free space before committing to shelf insertion.
    rgb2,z2,T2=map(np.stack,zip(*[image(y,Z,dy,dz,True) for dy,dz in ((-.244,.136),(.244,.211))]))
    capture=poseArm().copy()
    with at(out):estimate=solve10.held_estimate(cmd,z2,T2,capture)
    row['held']=estimate
    servo=plan['recipe'].get('servo',{})
    params=servo.get(str(k)+'/'+str(est),servo.get(str(k),servo.get('default')))
    if params:
     applied=solve10.aim(cmd,estimate,capture,params)
     if applied["status"]=='out_of_envelope':bad='unsafe_insert'
     if applied["status"]=="updated":
      steps[22:]=applied['patch']
      (out/'checks'/f'patch{idx:03}.json').write_text(json.dumps(applied,allow_nan=False))
     row['feedback']={key:val for key,val in applied.items() if key!='patch'}
    push=plan['recipe'].get('nudge',{}).get(str(k)+'/'+str(est),[])
    if push:
     try:
      vertical=est>0 and k==35
      extra=solve10.seat_push(steps[:26] if vertical else steps,push)
      if vertical:
       del steps[26:]
       steps[25][2]=.100
      row["extra"] = len(extra)
      steps.extend(extra)
      (out/'checks'/f'push{idx:03}.json').write_text(json.dumps(extra))
     except ValueError as exc:row['no_push']=str(exc)
    np.savez_compressed(views/f'h{idx:03}.npz',rgb=rgb2,z=z2,T=T2,q=capture,frame=len(trace)-1)
  if bad and not trace:phase='reset'
  last=read()
  if not bad:
   hits.clear();sim.step(steps=240)
  final=read()
  pos=float(np.linalg.norm(final[i,:3]-goal));deg=float(tilt(final[i]))
  motion=float(np.linalg.norm(final[i,:3]-last[i,:3]))
  drift=max(drift,float(np.linalg.norm(final[non,:3]-starts[non,:3],axis=1).max()))
  maxangle=max(maxangle,float(tilt(final[non]).max()))
  if not bad and (drift>.003 or maxangle>1 or hits):bad='contact_or_drift'
  if not bad and not gripped:bad='no_grasp'
  if not bad and (deg>5 or pos>.015 or motion>.002):bad='pose'
  if not bad and (not wrist or max(wrist)>5.):bad='wrist'
  if not bad and (not mouth or max(mouth)>8.):bad='mouth'
  if not bad and peak[0]>50.:bad='force'
  if not bad and not row['match']:bad='direction'
  ok=not bad
  # Penalize the first hazard, and reward smooth progress before contact.
  r=.22*min(1.,len(trace)/200)+.55*np.exp(-nearest/.03)+.24*touch+.65*gripped+1.3*min(maxlift/.11,1)+1.5*maxup
  if gripped:r+=1.4*np.exp(-pos/.05)*max(0.,1-deg/55)
  if bad in ('force','cart_drift','other_contact','neighbour','fall','nonfinger','self_contact','contact_or_drift','invalid_start'):r-=1.35
  if ok:r+=6.
  info=dict(idx=idx,sku=k,asset=o['sku'],seed=seed,mode=mode,variant=variant,init='broad' if broad else 'side',reset_tries=reset_tries,tilt0=start_tilt,phase=phase,success=ok,failure=bad,reward=float(r),tilt=deg,err_m=pos,drift_m=drift,neighbour_deg=maxangle,nearest_m=float(nearest),touch=touch,grip=gripped,peak_force_N=peak[0],base_m=worst_cart,peak_lift=maxlift,peak_axis=maxup,contacts=sorted(contacts)[:8],action=u.tolist(),steps=len(trace))
  np.savez_compressed(out/f'roll_{idx:07}.npz',origin=origin,goal=goal,target=trace,actual=jtrace,cart=ctrace)
  info['wrist']=wrist[-1] if wrist else None
  info.update(mouth_peak=max(mouth) if mouth else None,wrist_peak=max(wrist) if wrist else None, motion_m=motion, neighbour=culprit,final=final[i].tolist(),goal=goal.tolist())
  row.update(info)
  return row

 log=out/'trials.jsonl'
 done={r['idx'] for r in map(json.loads,log.read_text().splitlines())} if log.exists() else set()
 for cmd in plan['rows']:
  guard()
  if cmd['idx'] in done:continue
  r=execute(cmd)
  with log.open('a') as f:
   f.write(json.dumps(r,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
  print('TRIAL',r['idx'],r['side'],r['match'],r['phase'],r['failure'],flush=True)
 print('COMPLETE',len(plan['rows']),flush=True)
 tl.stop();tl.commit()
except BaseException:
 traceback.print_exc()
 sys.stdout.flush();sys.stderr.flush()
 os._exit(1)
app.close()
