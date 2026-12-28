"""Simulation-only 96 withdrawal regression. Use the 29 planner on the current visual command; no ground-truth input."""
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
app=SimulationApp(dict(headless=True,active_gpu=0,physics_gpu=0,multi_gpu=False,fast_shutdown=True,width=640,height=480,disable_viewport_updates=True,renderer='RealTimePathTracing',denoiser=True))
try:
 import omni.timeline,omni.usd,omni.physx,omni.replicator.core as rep
 from isaacsim.core.simulation_manager import SimulationManager as sim
 from isaacsim.core.experimental.prims import Articulation,RigidPrim
 from pxr import Usd,UsdGeom as G,Gf,UsdPhysics as U,PhysxSchema,PhysicsSchemaTools
 import numpy as np,cv2,torch
 from sim.asset_spec import DofMap,DOF_NAMES,READY_Q16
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
 watch='/World/Stock/sku_030'
 PhysxSchema.PhysxContactReportAPI.Apply(s.GetPrimAtPath(watch)).CreateThresholdAttr().Set(0)
 first_stock={}
 stamp=['reset',-1]
 hits=set()
 peak=[0.];instant=[0.]
 contact_errors=[]
 def contact(headers,data):
  forces={}
  for hd in headers:
   if not hd.num_contact_data:continue
   l,r=[str(PhysicsSchemaTools.intToSdfPath(t)) for t in (hd.actor0,hd.actor1)]
   if watch in (l,r):
    other=l if r==watch else r
    if other.startswith('/World/Stock/'):first_stock.setdefault(other,list(stamp))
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

 out=root/'nero3020'
 assert cert['version']=='6b12e864d1b76528bfc19370d42c578031865af4e1f50ea9af1906ef8682dfc9'
 def guard():
  for name in ('PAUSE','MIGRATING','BUILDING','nero3020/STOP'):
   if (root/name).exists():raise InterruptedError(name)
 def place(k,idx,trial):
  assert k==10 and trial==0
  spec=case['force_case']
  i=3*k
  o=items[i]
  y=o['xyz'][1];lv=.4*o['level'];Z=lv+.18
  non=np.arange(108)!=i
  poses=starts.copy()
  poses[i,:3]=spec['center']
  poses[i,3:]=Rot.from_euler('z',spec['yaw'],degrees=True).as_quat()[[3,0,1,2]]
  raw=poses[np.argsort(order)]
  assert np.array_equal(raw[order],poses)
  reset_robot(y,lv)
  stock.set_world_poses(raw[:,:3].copy(),raw[:,3:].copy());stock.set_velocities(zero,zero)
  hits.clear();first_stock.clear();peak[0]=0.
  full=[];arms=[];cart=[]
  def tick(t):
   stamp[:]=['settle' if t<0 else 'push',t]
   sim.step(steps=1)
   if contact_errors:raise RuntimeError(contact_errors[0])
   full.append(read());arms.append(poseArm().copy())
   cart.append(array(robot.get_world_poses()[0])[0].copy())
  for t in range(-200,0):tick(t)
  up=full[-1]
  valid=tilt(up).max()<=1. and np.linalg.norm(up[:,:3]-poses[:,:3],axis=1).max()<=.003 and abs(up[i,2]-Z)<=.001 and not hits and not first_stock
  point=up[i,:3].copy()
  point[2]+=.88*o['bounds'][1][2]
  impulse=o['mass']*spec['speed']*np.array(spec['v'])
  if valid:
   stock.apply_forces_and_torques_at_pos(forces=np.array([240*impulse],np.float32),positions=np.array([point],np.float32),indices=[order[i]],local_frame=False)
   for t in range(720):
    tick(t)
    if first_stock or hits or full[-1][i,2]<Z-.07 or peak[0]>50.:break
  full=np.asarray(full);cart=np.asarray(cart)
  assert np.isfinite(full).all() and np.isfinite(arms).all() and np.isfinite(cart).all()
  final=full[-1,i]
  R=Rot.from_quat(final[[4,5,6,3]]).as_matrix()
  axis=R[:,2]
  sign=1 if axis[1]>0 else -1
  angle=np.degrees(np.arctan2(-sign*axis[0],sign*axis[1]))
  low=np.min(np.array(o['bounds'])*R[0,:],axis=0).sum()+final[0]
  drift=np.linalg.norm(full[:,non,:3]-starts[non,:3],axis=2).max()
  neigh=tilt(full[:,non]).max()
  dist=np.linalg.norm(full[-120:,i,:3]-final[:3],axis=1).max()
  rot=Rot.from_quat(full[-120:,i][:,[4,5,6,3]])
  change=np.degrees((rot[-1].inv()*rot).magnitude()).max()
  base=np.linalg.norm(cart-[BASE_X,y-DY,-.605],axis=1).max()
  cause='invalid_upright' if not valid else 'target_neighbour_contact' if first_stock else 'robot_contact' if hits or peak[0]>0 else 'cart_drift' if base>.005 else 'neighbour' if drift>.003 or neigh>1 else 'off_deck' if len(full)!=920 or final[2]<Z-.01 or low<.42 else 'not_side' if not 68<tilt(final)<112 else 'not_still' if dist>.002 or change>1 else ''
  bottom=final[:3]+R@np.array([-.00029544997960329056,.0014453493058681488,0])
  np.savez_compressed(out/'fall.npz',poses=full,arm=np.asarray(arms),cart=cart,lift=lv,point=point,impulse=impulse,origin=bottom,reset=poses,axis=axis)
  diag=dict(cause=cause,frames=len(full),impulse=impulse.tolist(),point=point.tolist(),origin=bottom.tolist(),axis=axis.tolist(),yaw=float(angle),tilt=float(tilt(final)),first_stock=first_stock.copy(),hits=sorted(hits),motion_mm=1000*float(dist),motion_deg=float(change),neighbour_mm=1000*float(drift),neighbour_deg=float(neigh),base_mm=1000*float(base),front_mm=1000*float(low-.42),side=sign)
  (out/'fall.json').write_text(json.dumps(diag,allow_nan=False))
  return y,lv,sign,len(full),diag
 def tilt(a):
  return np.degrees(np.arccos(np.clip(1-2*(a[...,4]**2+a[...,5]**2),-1.,1.)))

 planroot=root/'nero3020/vsolve33'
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
 from ground import Rejected,cluster_indices,rigid,cKDTree
 def cloud2(m,h,diam):
  pts=[]
  for z,T in zip(m['z'],m['T']):
   v,u=np.where(z>0);d=z[v,u]/1e4
   a=np.c_[(u-127.5)*d/192,(95.5-v)*d/192,-d]@T[:3,:3].T+T[:3,3]
   a=a[(a[:,0]>.389)&(a[:,0]<.527)&(abs(a[:,1])<.145)&(a[:,2]>.005)&(a[:,2]<diam+.023)]
   pts.extend(a)
  p=np.array(pts)
  if len(p)<90:raise Rejected('no_points_'+str(len(p)))
  groups=cluster_indices(p)
  if not groups:raise Rejected('isolated')
  g=max(groups,key=lambda j:len(j)/(1+np.linalg.norm(p[j,:2].mean(0)-[.46,0.])*32))
  p=p[g]
  if len(p)<75:raise Rejected('partial')
  return p
 def register(m,model):
  sx,sy,h=np.ptp(model['bounds'],axis=0)
  xyz=model['xyz'].astype(float);tree=cKDTree(xyz)
  p=cloud2(m,h,max(sx,sy))
  pri=None
  assert abs(sx-sy)>=.009
  runs=[]
  for sign in [-1,1]:
   opts=[]
   for roll in [0,1,2,3]:
    R=rx(-sign*np.pi/2)@rz(roll*np.pi/2)
    z=(sy if roll%2==0 else sx)*.5
    c=np.array([np.clip(np.quantile(p[:,0],.03)+(.5*sx if roll%2==0 else .5*sy),.419,.497),0.,z])
    c[1]=np.clip(np.mean(np.quantile(p[:,1],[.003,.997])),-.042,.042)
    for it in range(40):
     dist,j=tree.query((p-c)@R)
     ok=dist<=max(.0023,np.quantile(dist,.91))
     R,c=rigid(xyz[j[ok]],p[ok])
    err=tree.query((p-c)@R)[0]
    d=np.mean(np.minimum(err,.010))+.2*max(0.,abs(c[2]-z)-.005)
    opts.append((d,c,R,roll))
   runs.append(min(opts,key=lambda row:row[0]))
  runs.sort(key=lambda r:r[0]);score,c,R,roll=runs[0]
  gap=runs[1][0]-score
  side=int(np.sign(R[1,2]))
  meta=dict(points=len(p),mm=float(score*1000),gap_mm=float(gap*1000),side=side,center=c.tolist(),axis=R[:,2].tolist(),radial=pri,roll=roll)
  meta["extent"]=np.quantile(p[:,1],[.003,.997]).tolist()
  if meta['mm']>1.25 or meta['gap_mm']<.15:raise Rejected('ambiguous')
  return meta,c,R
 # This process only: estimate the lateral shift from the observed carton ends.
 solve10.ground.register=register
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
 cases=json.loads(r'''[{"src":"test213","sha":"c3a16d19378e1e287d0b830b8389d9bef266caafbadc300ce9847d39ea3d55aa","seed":281222700,"idx":10,"yaw":0,"label":"push0","mode":"edge","force_case":{"sign":1,"j":0,"yaw":90,"angle":0,"speed":0.285,"center":[0.475,-1.0082910079956056,0.182],"v":[0,1,0],"gap_mm":[9.09288587633833,13.131841914480024,27.042818470691454,20.255558036103018]}},{"src":"test213","sha":"c3a16d19378e1e287d0b830b8389d9bef266caafbadc300ce9847d39ea3d55aa","seed":281222701,"idx":10,"yaw":0,"label":"push1","mode":"edge","force_case":{"sign":1,"j":1,"yaw":92,"angle":2,"speed":0.305,"center":[0.479,-1.0122910079956056,0.182],"v":[-0.03489949670250097,0.9993908270190958,0],"gap_mm":[5.211292501908216,8.17522731118836,29.63559490009282,14.670591444605696]}},{"src":"test213","sha":"c3a16d19378e1e287d0b830b8389d9bef266caafbadc300ce9847d39ea3d55aa","seed":281222702,"idx":10,"yaw":0,"label":"push2","mode":"edge","force_case":{"sign":1,"j":2,"yaw":88,"angle":-2,"speed":0.295,"center":[0.472,-1.0042910079956056,0.182],"v":[0.03489949670250097,0.9993908270190958,0],"gap_mm":[5.137263589052199,8.249256224044377,21.5787451542111,22.7274411904872]}},{"src":"test213","sha":"c3a16d19378e1e287d0b830b8389d9bef266caafbadc300ce9847d39ea3d55aa","seed":281222703,"idx":10,"yaw":0,"label":"push3","mode":"edge","force_case":{"sign":1,"j":3,"yaw":92.7,"angle":2.7,"speed":0.32,"center":[0.481,-1.0062910079956056,0.182],"v":[-0.047106450709642665,0.99888987496197,0],"gap_mm":[4.467727809372713,5.853374663352895,23.208628328087677,20.124323963120805]}},{"src":"test213","sha":"c3a16d19378e1e287d0b830b8389d9bef266caafbadc300ce9847d39ea3d55aa","seed":281222704,"idx":10,"yaw":0,"label":"push4","mode":"edge","force_case":{"sign":1,"j":4,"yaw":87.3,"angle":-2.7,"speed":0.315,"center":[0.471,-1.0102910079956056,0.182],"v":[0.047106450709642665,0.99888987496197,0],"gap_mm":[3.8162269700948714,6.504875502630569,27.131893990768653,16.20105830043972]}},{"src":"test213","sha":"c3a16d19378e1e287d0b830b8389d9bef266caafbadc300ce9847d39ea3d55aa","seed":281222705,"idx":46,"yaw":0,"label":"push5","mode":"edge","force_case":{"sign":-1,"j":0,"yaw":90,"angle":0,"speed":0.285,"center":[0.475,-0.8042910079956055,0.182],"v":[0,-1,0],"gap_mm":[9.09288587633833,13.131841914480024,19.26306829820024,25.800802479480247]}},{"src":"test213","sha":"c3a16d19378e1e287d0b830b8389d9bef266caafbadc300ce9847d39ea3d55aa","seed":281222706,"idx":46,"yaw":0,"label":"push6","mode":"edge","force_case":{"sign":-1,"j":1,"yaw":88,"angle":2,"speed":0.305,"center":[0.479,-0.8002910079956055,0.182],"v":[-0.03489949670250097,-0.9993908270190958,0],"gap_mm":[5.211292501908216,8.097244185863438,13.679462907218443,28.39357890888161]}},{"src":"test213","sha":"c3a16d19378e1e287d0b830b8389d9bef266caafbadc300ce9847d39ea3d55aa","seed":281222707,"idx":46,"yaw":0,"label":"push7","mode":"edge","force_case":{"sign":-1,"j":2,"yaw":92,"angle":-2,"speed":0.295,"center":[0.472,-0.8082910079956055,0.182],"v":[0.03489949670250097,-0.9993908270190958,0],"gap_mm":[5.059280463727278,8.249256224044377,21.736312653100164,20.336729162999887]}},{"src":"test213","sha":"c3a16d19378e1e287d0b830b8389d9bef266caafbadc300ce9847d39ea3d55aa","seed":281222708,"idx":46,"yaw":0,"label":"push8","mode":"edge","force_case":{"sign":-1,"j":3,"yaw":87.3,"angle":2.7,"speed":0.32,"center":[0.481,-0.8062910079956055,0.182],"v":[-0.047106450709642665,-0.99888987496197,0],"gap_mm":[4.467727809372713,5.748115029363898,19.134314805975272,21.966612336876466]}},{"src":"test213","sha":"c3a16d19378e1e287d0b830b8389d9bef266caafbadc300ce9847d39ea3d55aa","seed":281222709,"idx":46,"yaw":0,"label":"push9","mode":"edge","force_case":{"sign":-1,"j":4,"yaw":92.7,"angle":-2.7,"speed":0.315,"center":[0.471,-0.8022910079956055,0.182],"v":[0.047106450709642665,-0.99888987496197,0],"gap_mm":[3.710967336105986,6.504875502630569,15.211049143294186,25.889877999557555]}}]''')
 name="axsplit_2320"
 assert __debug__ and run=="r01"
 guard()
 def verify_case(c):
  f=root/'nero3020'/(c['src']+'.json')
  assert hashlib.sha256(f.read_bytes()).hexdigest()==c['sha']
  spec=json.loads(f.read_bytes())
  assert spec['mode']==c['mode'] and spec['seed']==3823763
  spec["seed"]=c["seed"]
  return spec
 for c in cases:verify_case(c)

 plan=verify_case(cases[0])
 assert plan['scene']==cert['version']
 parent=root/'nero3020'/name
 parent.mkdir(exist_ok=False)
 (parent/'manifest.json').write_text(json.dumps(dict(cases=cases,worker=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scene=cert['version'])))
 out=parent
 views=parent/'views'
 (out/'checks').mkdir(exist_ok=True)
 for f,h in plan['code'].items():assert hashlib.sha256((planroot/f).read_bytes()).hexdigest()==h
 assert solve10.ground.scene==cert['version']
 import inspect
 planner=solve10.ground
 src=inspect.getsource(planner.paths)
 old='choices=np.arange(.17,.299,.02)'
 assert src.count(old)==1
 scope=vars(planner).copy()
 assert src.count(' steps=skill(h,w,u,thick)')==1
 assert src.count('backoff=np.clip(.005-margin(angle),0,.011)')==1
 src=src.replace('backoff=np.clip(.005-margin(angle),0,.011)','backoff=np.clip(.005-margin(angle),0,.016 if side<0 else .011)')
 src=src.replace(old,'choices=np.arange(.17,.469 if side<0 else .309,.02)')
 exec(src.replace(' steps=skill(h,w,u,thick)',""" if k==10:
  dx=np.clip(c[0]-(.0115 if side<0 else .010)-(.452+u[0]*.010),-.005,.004)
  dx=min(dx,(fit['margin_mm']-3.75)*.001)
  u[4]+=(.0068 if side==1 else .003)/.015
  if side<0:dx=min(dx,.46545-(.452+u[0]*.010))
  u[0]+=dx/.010
  fit['adjust_mm']=1000*dx
  fit['margin_mm']-=1000*dx
  if fit['margin_mm']<3:raise Rejected('new_margin')
 steps=skill(h,w,u,thick)"""),scope)
 planner.paths=scope['paths']
 from skill_path96 import solve,lo,hi,joints
 speed=np.array([float(joints['left_joint'+str(i)].find('limit').get('velocity')) for i in range(1,8)])
 from skill_path96 import delta,least_squares
 def revise(old,margin):
     l,h=lo+margin,hi-margin
     if np.all((old>=l)&(old<=h)):return old
     T=fk(old)
     w=np.array([1,1,1,.22,.22,.22])
     def fun(x):return np.r_[w*delta(fk(x),T[:3,3],T[:3,:3]),.0001*(x-old)]
     def jac(x):return np.vstack((-fk(x,True)[1]*w[:,None],np.eye(7)*.0001))
     return least_squares(fun,np.clip(old,l,h),jac=jac,bounds=(l,h),max_nfev=160,gtol=1e-12,xtol=1e-12,ftol=1e-12).x
 def pace(steps):
  for j in range(9,22):
   assert steps[j][0] in ('lift','clear','rise_clear','turn')
   steps[j][3]*=1.55 if j>=14 else 1.35
 def rear(applied):
  return Rot.from_rotvec(applied['rotation']).apply(applied['pred'][3:])
 def test(row,margin):
     steps=row['path']
     old=np.array([v[1] for v in steps])
     new=old.copy()
     for j in [1,2,3]:new[j]=revise(old[j],margin)
     out=[]
     for j in range(1,5):
         end=fk(old[j])
         e=delta(fk(new[j]),end[:3,3],end[:3,:3])
         n=int(np.ceil(31.5*steps[j][3]))
         v0=max(abs(old[j]-old[j-1]))*45/n
         dist=abs(new[j]-new[j-1])
         m=max(n,int(np.ceil(45*max(dist/np.minimum(v0,speed))-1.e-10)))
         x=np.linspace(0,1,8*m+1)[:,None]
         a=x*x*(3-2*x)
         dev=[]
         for q,r in zip(old[j-1]+a*(old[j]-old[j-1]),new[j-1]+a*(new[j]-new[j-1])):
             t=fk(q)
             dev.append(delta(fk(r),t[:3,3],t[:3,:3]))
         z=np.array(dev)
         out.append(dict(k=j,q=new[j].tolist(),n0=n,n=m,old_peak=v0,peak=max(dist)*45/m,margin=min(np.minimum(new[j]-lo,hi-new[j])),end_mm=1000*np.linalg.norm(e[:3]),end_deg=np.degrees(np.linalg.norm(e[3:])),path_mm=1000*max(np.linalg.norm(z[:,:3],axis=1)),path_deg=np.degrees(max(np.linalg.norm(z[:,3:],axis=1)))))
     return dict(label=row['label'],source=row['digest'],margin=margin,nodes=out)
 def route(case):
     src=np.asarray(case['release'])
     T=fk(src)
     H=T[:3,:3]
     q=src
     nodes=[]
     prev=src
     orig=0.
     for _,target,g,dur,_ in case['tail']:
         orig=max(orig,max(abs(np.asarray(target)-prev))*45/np.ceil(dur*31.5))
         prev=np.asarray(target)
     for depth in [0,10,20,30,40]:
         p=T[:3,3]-(depth*H[:,2]+(1.0 if case['side']==1 else -0.6)*H[:,1])/1000
         z,dist,angle=solve(p,H,q,.001,100)
         assert dist<.0001 and angle<.004
         nodes.append([z.tolist(),dist,angle])
         q=z
     for step in case['tail']:
         nodes.append([step[1],step[4],0])
     path=[]
     prev=src
     for k,(pos,dist,angle) in enumerate(nodes):
         z=np.array(pos)
         count=max(4,int(np.ceil(45*max(abs(z-prev))/orig)))
         if k>=5: count=max(count,int(np.ceil(case['tail'][k-5][3]*31.5)))
         assert np.all(lo<z) and np.all(z<hi)
         v=45*abs(z-prev)/count
         assert np.all(v<speed) and max(v)<=orig+1e-8
         path.append(dict(q=pos,n=count,peak=float(max(v)),margin=float(min(np.minimum(z-lo,hi-z))),err=dist,angle=angle))
         prev=z
     return dict(tag=case['tag'],idx=case['idx'],source=case['sha'],release=case["release"],gap=.100,peak0=orig,nodes=path)
 def center_route(case):
     src=np.asarray(case['release'])
     T=fk(src)
     H=T[:3,:3]
     q=src
     nodes=[]
     prev=src
     orig=0.
     for _,target,g,dur,_ in case['tail']:
         orig=max(orig,max(abs(np.asarray(target)-prev))*45/np.ceil(dur*31.5))
         prev=np.asarray(target)
     for depth in [0,10,20,30,40]:
         p=T[:3,3]-(depth*H[:,2]+(-case['center'])*H[:,1])/1000
         z,dist,angle=solve(p,H,q,.001,100)
         assert dist<.0001 and angle<.004
         nodes.append([z.tolist(),dist,angle])
         q=z
     for step in case['tail']:
         nodes.append([step[1],step[4],0])
     path=[]
     prev=src
     for k,(pos,dist,angle) in enumerate(nodes):
         z=np.array(pos)
         count=max(10 if k==0 else 4,int(np.ceil(45*max(abs(z-prev))/orig)))
         if k>=5: count=max(count,int(np.ceil(case['tail'][k-5][3]*31.5)))
         assert np.all(lo<z) and np.all(z<hi)
         v=45*abs(z-prev)/count
         assert np.all(v<speed) and max(v)<=orig+1e-8
         path.append(dict(q=pos,n=count,peak=float(max(v)),margin=float(min(np.minimum(z-lo,hi-z))),err=dist,angle=angle))
         prev=z
     return dict(tag=case['tag'],idx=case['idx'],source=case['sha'],release=case["release"],gap=.100,peak0=orig,nodes=path)

 def centered(z,T,Q,xyz,heading):
  from scipy.spatial import cKDTree
  tip=fk(Q[:7]).copy()
  tip[:3,3]+=[BASE_X,-DY,-.18]
  H=tip[:3,:3]
  obs=[]
  for img,C in zip(z,T):
     j,i=np.where(img>0)
     dep=img[j,i]/1e4
     p=np.c_[(i-127.5)*dep/192,(95.5-j)*dep/192,-dep]@C[:3,:3].T+C[:3,3]
     a,b,c=((p-tip[:3,3])@H).T
     keep=(abs(a)>.033)&(p[:,2]>.012)&(p[:,2]<.2)&(np.abs(b)<.054)&(c>-.020)&(c<.052)&(p[:,0]<.523)
     obs.append(p[keep])
  cloud=np.vstack(obs)
  if len(cloud)<200:raise ValueError("insufficient points")
  tree=cKDTree(xyz)
  best=None
  for yaw in [-.10,0.,.10]:
     a=heading+yaw
     c=tip[:3,3]+H[:,2]*.018
     c[2]=.09832
     R=Rot.from_euler('z',a).as_matrix()
     for t in range(60):
         ds,ix=tree.query((cloud-c)@R)
         keep=ds<np.interp(t,[0,9,25,59],[.014,.007,.0035,.0025])
         if keep.sum()<180:break
         m=xyz[ix[keep]]
         p=cloud[keep]
         u,s,v=np.linalg.svd((p-p.mean(0)).T@(m-m.mean(0)))
         R=u@np.diag([1.,1.,np.linalg.det(u@v)])@v
         c=p.mean(0)-R@m.mean(0)
     ds=tree.query((cloud-c)@R)[0]
     loss=np.minimum(ds,.005).mean()
     if best is None or loss<best[0]:best=loss,c,R,ds
  err,c,R,ds=best
  projected=(xyz@R.T+c-tip[:3,3])@H
  section=projected[(abs(projected[:,0])<.028)&(projected[:,2]<.0238)]
  if len(section)<300:raise ValueError("unobserved section")
  edges=np.array([section[:,1].min(),section[:,1].max()])*1000
  return dict(n=len(cloud),err=err*1000,good=float(np.mean(ds<.003)),offset=float(edges.mean()),edges=edges.tolist(),center=c.tolist(),R=R.tolist(),axis=float((c-tip[:3,3])@H[:,1]*1000))
 def execute(cmd):
  idx,k=cmd['idx'],cmd['sku']
  assert k==idx%36==10
  i=3*k;o=items[i]
  invalid_positions=[]
  for trial in range(1):
   y,lv,direction,settle_steps,diag=place(k,idx,trial)
   if diag['cause']:
    return dict(idx=idx,sku=k,seed=plan['seed']+idx*19,side=direction,success=False,phase='disturbance',failure=diag['cause'],grip=False,fall=diag)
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
  if invalid_positions:
   row.update(failure="invalid_start",phase="reset")
   return row
  if cmd['status']!='ok':return row
  from copy import deepcopy
  steps=[list(v) for v in deepcopy(cmd['steps'])]
  if est==1:
   pace(steps)
   for j in (6,7,8,14,15,16):
    assert steps[j][0] in ('descend','align','close','turn')
    steps[j][3]*=2.6 if j<=8 else 1.4
   (out/'checks'/f'revised{idx:03}.json').write_text(json.dumps(steps,allow_nan=False))
  if est==-1:
   assert k==10
   for j in (18,19,20):
    assert steps[j][0]=='turn'
    steps[j][3]*=1.45
   for j in (6,7,8):
    assert steps[j][0] in ('descend','align','close')
    steps[j][3]*=3.8 if j==8 else 2.6
  assert k==10
  if est in (-1,1):
   back=planner.manifest[3*k+1]
   edge=back['xyz'][0]-min(np.ptp(back['bounds'],axis=0)[:2])*.5
   gap=floor=pads=1.
   for j in range(5,11):
    for a in np.linspace(0,1,33):
     T=fk(np.array(steps[j-1][1])*(1-a)+np.array(steps[j][1])*a)
     gap=min(gap,edge-(T[0,:3]@planner.palm.T).max()-T[0,3]-solve10.BASE_X)
     g=steps[j-1][2]*(1-a)+steps[j][2]*a
     pads=min(pads,edge-max(((p+[0,sd*g*.5,0])@T[0,:3]).max() for p,sd in zip(planner.pads,[1,-1]))-T[0,3]-solve10.BASE_X)
     floor=min(floor,planner.clearance(T,g))
     for measured in (.096,.100):
      pads=min(pads,edge-max(((p+[0,sd*measured*.5,0])@T[0,:3]).max() for p,sd in zip(planner.pads,[1,-1]))-T[0,3]-solve10.BASE_X)
      floor=min(floor,planner.clearance(T,measured))
   row.update(pads_mm=pads*1000,palm_mm=gap*1000,floor_mm=floor*1000)
   if not (pads>=.003 and gap>=.003 and floor>=.0038):
    row.update(failure='rear_sweep',phase='preflight')
    return row
  if est==-1:
   assert [step[0] for step in steps[:5]]==['fold','raise','raise','approach','approach']
   result=test(dict(path=steps[:10],label=case['label'],digest=cmd['view']),.003)
   (out/'checks'/f'avoid{idx:03}.json').write_text(json.dumps(result,allow_nan=False))
   for v in result['nodes']:
    if not (v['margin']>=.002999 and v['end_mm']<.001 and v['end_deg']<.001 and v['path_mm']<.35 and v['path_deg']<.06 and v['peak']<=v['old_peak']+1e-9):
     row.update(failure='approach_ik',phase='preflight')
     return row
    j=v['k']
    steps[j][1]=v['q']
    if v['n']!=v['n0']:steps[j][3]=(v['n']-.1)/31.5
   (out/'checks'/f'revised{idx:03}.json').write_text(json.dumps(steps,allow_nan=False))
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
  telemetry=[]
  before=poseArm().tolist()
  row['withdraw_plan']='not_reached'
  if row['start_error_m']>.002:bad='start_changed'
  if not 68<start_tilt<112 or origin[2]<Z-.01:bad='invalid_start'
  force_guard=plan["recipe"].get(str(k)+'/'+str(est),{}).get('force_guard')
  relief=0.;row['relief_mm']=0.;row['phase_force_N']={}
  culprit={}; indexes=np.where(non)[0]
  first_move=None
  unloaded=0
  for knot,(phase_name,q,g,dur,e) in enumerate(steps):
   if bad:break
   if phase_name=='withdraw' and (row['withdraw_plan']!='ax40' or poseArm()[7]<.099):
    bad='withdraw_precondition'
    break
   if phase_name=='release' and phase=='release' and g==.100 and first_move is None:
    # Stationary image pair before the very first translation; no extra physics step.
    rgb3,z3,T3=map(np.stack,zip(*[image(y,Z,dy,dz,True) for dy,dz in ((-.244,.136),(.244,.211))]))
    q3=poseArm().copy()
    np.savez_compressed(views/f'post{idx:03}.npz',z=z3,T=T3,q=q3,frame=len(trace)-1)
    if contact_errors:raise RuntimeError(contact_errors[0])
    if q3[7]<.097 or q3[7]>=.100 or telemetry[-1]['force']>5.:
     bad='opening_envelope'
     break
    try:
     H3=fk(q3[:7])[:3,:3]
     heading=np.arctan2(H3[1,2],H3[0,2])+np.pi
     if est==1:
      if estimate.get("status")!="measured" or "A" not in estimate:
       bad='release_uncertain'
       break
      R3=H3@fk(capture[:7])[:3,:3].T@np.asarray(estimate["A"])
      heading=np.arctan2(R3[1,0],R3[0,0])
     if not np.isfinite(heading):raise ValueError("invalid heading")
     measured=centered(z3,T3,q3,np.load(planroot/'profiles/m10.npz')['xyz'],heading)
     measured['yaw_init']=float(heading)
     offset=measured['offset']
     row['pad_visual']=measured
     if measured['good']<.85 or measured['err']>1.5 or abs(offset)>5.8 or not np.isfinite(offset):
      bad='release_uncertain'
      break
     model=center_route(dict(tag=name,idx=idx,center=offset,sha=source,release=old[-3][1],tail=old[-2:]))
    except (ValueError,AssertionError,FloatingPointError,np.linalg.LinAlgError):
     bad='release_ik'
     break
    # Finish opening from 99 to 100 mm while recentering. No translation after the opening stroke until the stationary guard passes.
    first=model['nodes'][0]
    q=first['q']
    phase_name='release'
    dur=(first['n']-.1)/31.5
    e=first['err']
    first_move=knot
    rest=[['release',q,.100,.25,0.]]
    for node in model['nodes'][1:]:
     rest.append(['withdraw',node['q'],.100,(node['n']-.1)/31.5,node['err']])
    assert rest[-1][1]==old[-1][1]
    steps[knot:]=[['release',q,.100,dur,e]]+rest
    (out/'checks'/f'center{idx:03}.json').write_text(json.dumps(dict(model=model,post=measured,steps=steps[knot:],knot=knot),allow_nan=False))
   if phase_name=='withdraw' and phase=='release' and any(v['contacts'] or v['force']>0 for v in telemetry[-8:]):
    bad='release_contact'
    break
   phase=phase_name
   nextq=current.copy();nextq[:7]=q;nextq[7]=g
   count=max(4,int(np.ceil(dur*31.5)))
   cap=None
   if phase=='close' and 'align_hold' in row:
    dist=max(abs(nextq[:7]-current[:7]))
    count=max(count,int(np.ceil(dist*45/min(.15,float(np.min(speed))))))
    steps[knot][3]=(count-.1)/31.5
    row['close_ticks']=count*8
    (out/'checks'/f'revised{idx:03}.json').write_text(json.dumps(steps,allow_nan=False))
   delay=0
   if phase=='close' and est<0 and 'align_hold' in row:
    delay=int(np.ceil(count*.45))
    count+=delay
    row['delay_ticks']=delay*8
    row['close_ticks']=count*8
    steps[knot][3]=(count-.1)/31.5
    (out/'checks'/f'revised{idx:03}.json').write_text(json.dumps(steps,allow_nan=False))
   for j in range(count):
    p0=target(current,lv);span=target(nextq,lv)-p0
    instant[0]=0.
    if force_guard and relief>0.:
     shifted=current.copy()
     shifted[7]+=relief
     p0+=target(shifted,lv)-target(current,lv)
    for micro in range(1,9):
     t=(j+micro/8)/count;alpha=t*t*(3-2*t)
     if cap is not None:alpha=cap
     cmd_at=current+alpha*(nextq-current)
     issued=p0+alpha*span
     if delay:
      t_gap=max(0.,(j+micro/8-delay)/(count-delay))
      if cap is None:gap_at=t_gap*t_gap*(3-2*t_gap)
      issued-=target(cmd_at,lv)
      cmd_at[7]=current[7]+gap_at*(nextq[7]-current[7])
      issued+=target(cmd_at,lv)
     robot.set_dof_position_targets(issued)
     stamp[:]=[phase,len(trace)*8+micro-1]
     sim.step(steps=1)
     if phase=='align' and cap is None and instant[0]>0:
      cap=alpha
      row['align_hold']=dict(tick=stamp[1],force=instant[0],fraction=cap)
     if phase=='close' and cap is None and instant[0]>=(44.5 if est==1 else 40.):
      cap=alpha
      row['load_hold']=dict(tick=stamp[1],force=instant[0],fraction=cap,cmd=cmd_at.tolist())
     if first_stock or peak[0]>50. or contact_errors:
      row['stop_tick']=stamp[1]
      bad='target_neighbour_contact' if first_stock else 'force'
      break
    state=read()
    if not np.isfinite(state).all():raise ValueError('physics not finite')
    if contact_errors:raise RuntimeError(contact_errors[0])
    actual=poseArm()
    if np.any(actual[:7]<lo) or np.any(actual[:7]>hi):bad='joint_limit'
    if first_move is not None and knot>=first_move and instant[0]>5.:bad='release_load'
    if phase=='withdraw' and (hits or instant[0]>0):bad='withdraw_contact'
    if phase in ("place","release","seat_push"):wrist.append(float(np.degrees(np.arccos(np.clip(-fk(actual[:7])[2,0],-1.,1.)))))
    pose=array(robot.get_world_poses()[0])[0]
    ctrace.append(pose-[BASE_X,y-DY,-.605])
    worst_cart=max(worst_cart,float(np.linalg.norm(pose-[BASE_X,y-DY,-.605])))
    if worst_cart>.005:bad='cart_drift'
    if peak[0]>50.:bad='force'
    row['phase_force_N'][phase]=max(row['phase_force_N'].get(phase,0.),instant[0])
    telemetry.append(dict(k=knot,micro=micro,phase=phase,force=instant[0],contacts=sorted(hits),cmd=cmd_at.tolist(),gap=float(actual[7])))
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
    unloaded=unloaded+1 if 9<=knot<=21 and instant[0]==0 else 0
    if unloaded>=3 and not bad:bad='lost_load'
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
   current=cmd_at.copy() if delay else (nextq if cap is None else current+cap*(nextq-current))
   if phase=='close' and 'load_hold' in row and not bad:
    assert knot==8 and steps[9][0]=='lift'
    steps[8][1]=current[:7].tolist()
    steps[8][2]=float(current[7])
    dist=abs(np.asarray(steps[9][1])-current[:7])
    ticks=max(int(np.ceil(31.5*steps[9][3])),int(np.ceil(45*max(dist/speed))),int(np.ceil(45*abs(steps[9][2]-current[7])/.035)))
    steps[9][3]=(ticks-.1)/31.5
    (out/'checks'/f'revised{idx:03}.json').write_text(json.dumps(steps,allow_nan=False))
   if knot in (8,9,10) and not bad:
    window=telemetry[-3:]
    confirmed=sum(len(set(a for a,b in d['contacts'] if '/left_gripper_link' in a))>=2 and d['force']>=5. for d in window)
    row.setdefault('carry_gate',[]).append([knot,confirmed])
    if confirmed<2:
     bad='weak_close' if knot==8 else 'weak_lift'
     break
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
     if est in (-1,1):
      if applied['status']!='updated' or not np.isfinite(rear(applied)).all() or rear(applied)[0]>np.sin(np.deg2rad(4.)):
       bad='rear_sweep' if applied['status']=='updated' else 'unsafe_insert'
       (out/'checks'/f'reject{idx:03}.json').write_text(json.dumps(applied,allow_nan=False))
       row['feedback']={key:val for key,val in applied.items() if key!='patch'}
       break
      row["predicted_axis"]=rear(applied).tolist()
     if applied["status"]=='out_of_envelope':bad='unsafe_insert'
     if applied["status"]=="updated":
      source=hashlib.sha256(json.dumps(applied,allow_nan=False).encode()).hexdigest()
      row['live_patch']=source
      old=applied['patch']
      if est not in (-1,1) or old[-3][0]!='release' or old[-3][2]!=.099 or not all(v[0]=='withdraw' for v in old[-2:]):
       bad='withdraw_structure'
      else:
       try:
        model=route(dict(tag=name,idx=idx,side=est,sha=source,release=old[-3][1],tail=old[-2:]))
       except (ValueError,AssertionError,FloatingPointError):
        bad='withdraw_ik'
        break
       (out/'checks'/f'ik{idx:03}.json').write_text(json.dumps(model,allow_nan=False))
       extension=[['release',model['release'],.100,.25,0.]]
       for node in model['nodes']:
        extension.append(['withdraw',node['q'],.100,(node['n']-.1)/31.5,node['err']])
       assert extension[-1][1]==old[-1][1] and all(0<=s[2]<=.1 for s in extension)
       row['withdraw_plan']='ax40'
       (out/'checks'/f'axial{idx:03}.json').write_text(json.dumps(extension))
       steps[22:]=old[:-2]+extension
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
   hits.clear()
   settled=[]
   for tick in range(240):
    stamp[:]=['stand',tick]
    sim.step(steps=1)
    if contact_errors:raise RuntimeError(contact_errors[0])
    now=read();settled.append(now)
    drift=max(drift,float(np.linalg.norm(now[non,:3]-starts[non,:3],axis=1).max()))
    maxangle=max(maxangle,float(tilt(now[non]).max()))
    if first_stock or hits or peak[0]>50 or drift>.003 or maxangle>1:
     bad='stand_contact_or_drift'
     break
   np.savez_compressed(out/'stand.npz',poses=np.asarray(settled))
   row['stand_steps']=len(settled)
  if first_stock:bad='target_neighbour_contact'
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
  if first_move is not None:
   rec=[f for f in telemetry if f['k']>=first_move]
   row['centering_contacts']=sum(bool(f['contacts']) for f in rec)
   row['after_open_contacts']=sum(bool(f['contacts']) or f['force']>0 for f in rec if f['k']>first_move)
   touching={tuple(pair) for pair in telemetry[len(telemetry)-len(rec)-1]['contacts']} if rec else set()
   row['recontacts']=[]
   for t,f in enumerate(rec):
    now={tuple(pair) for pair in f['contacts']}
    if now-touching:row['recontacts'].append(t)
    touching=now
   row['centering_N']=max((f['force'] for f in rec),default=0.)
   if not bad and (row['after_open_contacts'] or row['recontacts']):bad='opening_recontact'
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
  (out/'frames.json').write_text(json.dumps(dict(before=before,frames=telemetry),allow_nan=False))
  return row

 log=parent/'trials.jsonl'
 for case in cases:
  guard()
  plan=verify_case(case)
  assert plan['scene']==cert['version'] and plan['code']==verify_case(cases[0])['code']
  out=parent/case['label']
  out.mkdir()
  (out/'profiles').symlink_to(planroot/'profiles',target_is_directory=True)
  views=out/'views'
  views.mkdir()
  (out/'checks').mkdir()
  cmd=next(c for c in plan['rows'] if c['idx']==case['idx'])
  r=execute(cmd)
  r['reference']=case['label']
  r['disturbance']='external'
  r['first_stock']=first_stock.copy()
  r['fall']=json.loads((out/'fall.json').read_bytes())
  with log.open('a') as f:
   f.write(json.dumps(r,allow_nan=False)+'\n')
   f.flush()
   os.fsync(f.fileno())
  print('TRIAL',r['reference'],r['seed'],r.get('withdraw_plan'),r['failure'],r.get('phase_force_N',{}).get('withdraw'),flush=True)
 print('COMPLETE',len(cases),flush=True)
 tl.stop();tl.commit()
except BaseException:
 traceback.print_exc()
 sys.stdout.flush();sys.stderr.flush()
 os._exit(1)
app.close()
