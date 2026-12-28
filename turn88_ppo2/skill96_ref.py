"""96 • Full-shelf skill trials using fixed vision weights. No training or optimizer."""
import sys,os,traceback,time,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
run=sys.argv[1]
os.chdir(root/'work')
sys.path.insert(0,str(Path.cwd()))
from gate96 import gate
cert=gate(run)
assert cert==json.loads((root/'checks'/run/'passed.json').read_text())
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,active_gpu=0,physics_gpu=0,multi_gpu=False,fast_shutdown=True,width=640,height=480,disable_viewport_updates=True,renderer='RealTimePathTracing',denoiser=True))
try:
 import omni.timeline,omni.usd,omni.physx,omni.replicator.core as rep
 from isaacsim.core.simulation_manager import SimulationManager as sim
 from isaacsim.core.experimental.prims import Articulation,RigidPrim
 from pxr import Usd,UsdGeom as G,Gf,UsdPhysics as U,PhysxSchema,PhysicsSchemaTools
 import numpy as np,cv2,torch
 from sim.asset_spec import DofMap,DOF_NAMES,READY_Q16
 from skill_path96 import BASE_X,DY,Rot,rx,rz,skill,fk
 from policy96 import Policy
 from broad_side96 import broad_side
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
 peak=[0.]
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
    peak[0]=max(peak[0],forces[l])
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
 def image(y,Z):
  # Fixed camera extrinsics in the mobile base frame. No simulator pose or ID channel.
  M=Gf.Matrix4d().SetLookAt(Gf.Vec3d(.133,y-.055,Z+.162),Gf.Vec3d(.455,y,Z+.062),Gf.Vec3d(0,0,1))
  view.Set(M.GetInverse());sync()
  for _ in range(2):
   rep.orchestrator.step(rt_subframes=3,pause_timeline=False,delta_time=0.,wait_for_render=True)
  if not tl.is_playing():tl.play();tl.commit()
  rgb=np.asarray(an.get_data())[:,:,:3].copy()
  assert rgb.shape==(192,256,3) and rgb.std()>3
  return rgb
 out=root/'skills'/os.environ['SKILL_ID']
 out.mkdir(exist_ok=True,parents=True)
 weights=root/'skills'/'fixed12.pt'
 assert hashlib.sha256(weights.read_bytes()).hexdigest()=='032ad73b60704a46098cf561c78e9212e46b71d8636ceffbd16e6a6ca08884de'
 state=torch.load(weights,weights_only=True,map_location='cpu')
 assert state['updates']==12 and state['stage']==cert['version']
 vision=Policy()
 vision.load_state_dict(state['net']);del state
 vision.to(device).eval().requires_grad_(False)
 @torch.inference_mode()
 def observe(rgb,h,w):
  x=torch.as_tensor(cv2.resize(rgb,(64,48),interpolation=cv2.INTER_AREA),device=device)[None]
  d=torch.tensor([[h/.3,w/.1]],dtype=torch.float32,device=device)
  return torch.tanh(vision(x,d)[0].mean[0]).cpu().numpy().astype(float)
 def tilt(a):
  return np.degrees(np.arccos(np.clip(1-2*(a[...,4]**2+a[...,5]**2),-1.,1.)))
 def run_episode(idx,k,seed,variant,mode):
  i=k*3;o=items[i];_,y,_=o['xyz']
  lv=.4*o['level'];Z=.18+lv
  rng=np.random.default_rng(seed)
  bounds=np.array(o['bounds']);sx,sy,h=bounds[1]-bounds[0]
  width=min(sx,sy)
  # Side-lying curriculum only. All 107 neighbours are present and dynamic.
  poses=starts.copy()
  rot=rz(rng.uniform(-.045,.045))@rx(-np.pi/2)@rz(np.pi*.5 if sx>sy else 0.)
  centre=(bounds[0]+bounds[1])/2
  poses[i,:3]=np.array([.455+rng.uniform(-.003,.003),y+rng.uniform(-.005,.005),Z+.003+max(sx,sy)/2])-rot@centre
  poses[i,3:]=Rot.from_matrix(rot).as_quat()[[3,0,1,2]]
  # Pair each motion candidate with identical starting conditions, including broad-face tests.
  broad=k in (28,30,31,32)
  thickness=max(sx,sy)
  if broad:
   poses[i],width,thickness=broad_side(o,np.random.default_rng(seed))
  raw=poses[np.argsort(order)]
  reset_robot(y,lv)
  stock.set_world_poses(raw[:,:3].copy(),raw[:,3:].copy());stock.set_velocities(zero,zero)
  sim.step(steps=175);sync()
  reset_tries=1
  # Score the first settled start. Do not silently reroll failed initializations.
  frame=image(y,Z)
  state=read();origin=state[i,:3].copy()
  start_tilt=float(tilt(state[i]))
  cv2.imwrite(str(out/('view_%05d.jpg'%idx)),frame[:,:,::-1])
  u=observe(frame,h,width)
  steps=skill(h,width,u,thickness,variant)
  goal=np.array([.491,y,Z])
  non=np.arange(108)!=i
  hits.clear();peak[0]=0.;worst_cart=0.
  trace=[];jtrace=[];ctrace=[];phase='reset';gripped=False;touch=False;maxup=0.;maxlift=0.;drift=0.;maxangle=0.;nearest=.5;bad='';contacts=set()
  itempath='/World/Stock/sku_%03d'%i
  current=READY_Q16.copy()
  if not 68<start_tilt<112 or origin[2]<Z-.01:bad='invalid_start'
  for phase_name,q,g,dur,e in steps:
   if bad:break
   phase=phase_name
   nextq=current.copy();nextq[:7]=q;nextq[7]=g
   count=max(4,int(np.ceil(dur*31.5)))
   for j in range(count):
    p0=target(current,lv);span=target(nextq,lv)-p0
    for micro in range(1,9):
     t=(j+micro/8)/count;alpha=t*t*(3-2*t)
     robot.set_dof_position_targets(p0+alpha*span)
     sim.step(steps=1)
    state=read()
    if not np.isfinite(state).all():raise ValueError('physics not finite')
    if contact_errors:raise RuntimeError(contact_errors[0])
    actual=poseArm()
    pose=array(robot.get_world_poses()[0])[0]
    ctrace.append(pose-[BASE_X,y-DY,-.605])
    worst_cart=max(worst_cart,float(np.linalg.norm(pose-[BASE_X,y-DY,-.605])))
    if worst_cart>.005:bad='cart_drift'
    if peak[0]>50.:bad='force'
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
    if drift>.003 or maxangle>1:bad='neighbour'
    if a[2]<Z-.07:bad='fall'
    if bad:break
   current=nextq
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
  ok=not bad
  # Penalize the first hazard, and reward smooth progress before contact.
  r=.22*min(1.,len(trace)/200)+.55*np.exp(-nearest/.03)+.24*touch+.65*gripped+1.3*min(maxlift/.11,1)+1.5*maxup
  if gripped:r+=1.4*np.exp(-pos/.05)*max(0.,1-deg/55)
  if bad in ('force','cart_drift','other_contact','neighbour','fall','nonfinger','self_contact','contact_or_drift','invalid_start'):r-=1.35
  if ok:r+=6.
  info=dict(idx=idx,sku=k,asset=o['sku'],seed=seed,mode=mode,variant=variant,init='broad' if broad else 'side',reset_tries=reset_tries,tilt0=start_tilt,phase=phase,success=ok,failure=bad,reward=float(r),tilt=deg,err_m=pos,drift_m=drift,neighbour_deg=maxangle,nearest_m=float(nearest),touch=touch,grip=gripped,peak_force_N=peak[0],base_m=worst_cart,peak_lift=maxlift,peak_axis=maxup,contacts=sorted(contacts)[:8],action=u.tolist(),steps=len(trace))
  np.savez_compressed(out/f'roll_{idx:07}.npz',origin=origin,goal=goal,target=trace,actual=jtrace,cart=ctrace)
  return info
 def log(name,data):
  line=json.dumps(data,allow_nan=False)
  with (out/name).open('a') as f:f.write(line+'\n')
  print(name,line[:480],flush=True)
 def load(name):
  path=out/name
  return list(map(json.loads,path.read_text().splitlines())) if path.exists() else []
 import collections
 # Trials are deterministic. Keep old rows for resume, including initialisation failures.
 results=load('trials.jsonl')
 cache={(a['sku'],a['seed'],a['variant'],a['mode']):a for a in results}
 def trial(k,seed,v,mode):
  key=k,seed,v,mode
  if key in cache:return cache[key]
  t=time.monotonic()
  a=run_episode(len(results),k,seed,v,mode)
  a['wall_s']=round(time.monotonic()-t,2)
  log('trials.jsonl',a);results.append(a);cache[key]=a
  if (out/'pause_after_trial').exists():
   print('PAUSED_AT_TRIAL',len(results),flush=True)
   tl.stop();tl.commit();app.close()
   os._exit(0)
  return a
 order36=[31,32,19,8,2,24,1,7,0,30,28,34,35,33]
 order36 += [k for k in range(36) if k not in order36]
 plan=dict(order=order36,development=[960410,960411],recheck=list(range(960510,960515)),candidates=[0,1,2],
  fixed_policy='032ad73b60704a46098cf561c78e9212e46b71d8636ceffbd16e6a6ca08884de',scene=cert['version'],
  code={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['skill96.py','skill_path96.py','broad_side96.py','policy96.py']})
 pp=out/'plan.json'
 if pp.exists():assert json.loads(pp.read_text())==plan
 else:pp.write_text(json.dumps(plan,indent=2))
 print('SKILL_READY',run,out,flush=True)
 for seed in plan['development']:
  for k in order36:
   a=trial(k,seed,1,'development')
   # Follow each failed motion with a slower, shallower variant on the same pose.
   if not a['success'] and a['failure'] not in ('invalid_start',):trial(k,seed,2,'development')
   trial(k,seed,0,'development')
 for k in order36:
  def rank(v):
   rows=[r for r in results if r['sku']==k and r['mode']=='development' and r['variant']==v]
   return (sum(r['success'] for r in rows),len(rows)==2,sum(r['reward'] for r in rows),-v)
  chosen=max([0,1,2],key=rank)
  if chosen==2:
   for seed in plan['development']:trial(k,seed,2,'development')
   chosen=max([0,1,2],key=rank)
  rows=[trial(k,seed,chosen,'recheck') for seed in plan['recheck']]
  if not any(a['sku']==k for a in load('summary.jsonl')):
   log('summary.jsonl',dict(sku=k,variant=chosen,side_recheck=sum(x['success'] for x in rows),total=len(rows),failures=collections.Counter(x['failure'] for x in rows if x['failure']),accepted_as_disturbance=False))
 print('SKILL_SWEEP_FINISHED',len(results),flush=True)
 tl.stop();tl.commit()
except BaseException:
 traceback.print_exc()
 sys.stdout.flush();sys.stderr.flush()
 os._exit(1)
app.close()
