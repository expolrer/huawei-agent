"""In-simulation paired order verification, 240 Hz contacts, 20 Hz controls."""
import itertools
from path96 import solve,orientation
def shape(k):
 it=items[3*k]
 box=np.array(list(itertools.product(*np.array(it['bounds']).T)))
 rot=R.from_quat(np.roll(it['q'],-1)).as_matrix()
 return box,box@rot.T
def collect(jobs,dest,stream=True):
 ts=time.monotonic()
 ks=[job['sku'] for job in jobs]
 assert len(ks)==N
 ii=np.arange(N);jj=np.array(ks)*3+np.array([j["depth"] for j in jobs])
 ys,lvs=config(ks)
 ofs=np.array([[j['dx'],j['dy']] for j in jobs])
 labels=['live']*515
 actions=np.broadcast_to(READY_Q16[:8],(len(labels),N,8)).astype(np.float64).copy()
 last=actions[0].copy();vel=np.zeros_like(last[:,:7])
 grasped=np.zeros(N,bool);extracted=grasped.copy()
 before=stock88(jobs)
 reset=before.copy()
 canonical=np.asarray([o['q'] for o in items],dtype=np.float32)[:,[1,2,3,0]]
 assert np.min(abs((reset[:,:,3:]*canonical).sum(-1)))>.99999
 reset[:,:,3:]=canonical

 # Establish a common parked state off the approach line before every new order.
 setarm(ys+.48,lvs)
 sim.step(steps=72)
 rt,tgt,shift88=station88(jobs,ys,lvs)
 # The stock is set once. The tray starts outside the workspace.
 park=np.c_[np.full(N,.300),ys+shift88[:,1]+.070+.442,lvs+.210,np.zeros((N,3)),np.ones(N)].astype('f')
 park[:,:3]+=offsets
 tray.set_transforms(cuda(park),ai)
 prevtray=cuda(park.copy())
 delivered=np.zeros(N,bool);steady=np.zeros(N,int);presented=np.zeros(N,bool)
 previous_obj=np.zeros((N,3))
 setstock(cuda(reset))
 sim.step(steps=175)
 poses=verify_station(ks,rt,tgt,shift88);init=arr(stock())
 # Retain the settled readback; set both arms and fingers before the first observation.
 archived=arr(arm.get_dof_positions())
 for key,limit in [('mount_mm',1),('link_mm',1),('base_mm',1),('lift_mm',1),('angle_deg',.5),('q_rad',np.radians(.5))]:
  print('STATION_CHECK',key,np.round([p[key] for p in poses],4),flush=True)
  for e,p in enumerate(poses):
   if p[key]>=limit:p['failed']=True
 invalid=[bool(p.get('failed')) for p in poses]
 rt,tgt,shift88=station88(jobs,ys,lvs)
 sim.get_physics_simulation_view().update_articulations_kinematic()
 np.testing.assert_array_equal(arr(arm.get_dof_positions()),arr(tgt))
 np.testing.assert_array_equal(init,arr(stock()))
 poses=verify_station(ks,rt,tgt,shift88)
 ready=arr(arm.get_dof_positions())
 start_world=arr(arm.get_root_transforms())
 def link_sample():
  a=arr(arm.get_link_transforms())[:,lsense].copy()
  a[:,:,:3]-=offsets[:,None]
  return a
 ready_links=link_sample()
 for e,j in enumerate(jj):
  p=poses[e]
  p.update(offset_xy=ofs[e].tolist(),settled_xyz=init[e,j,:3].tolist())
 dump(dest/'initial.json',poses)
 targets=np.broadcast_to(arr(tgt),(len(actions),N,len(names))).copy()
 targets[:,:,np.array(ix)[mapper.arm[:7]]]=actions[:,:,:7]
 targets[:,:,np.array(ix)[mapper.fingers[0]]]=actions[:,:,7:8]*[.5,-.5]
 cmds=cuda(targets)
 who=[int(PT.sdfPathToInt(p+'/Stock/sku_%03d'%j)) for p,j in zip(paths,jj)]
 non=np.ones((N,108),bool);non[ii,jj]=False
 active=np.ones(N,bool);fail=['']*N;end=['']*N;events=[[] for k in ks]
 corners=np.stack([shape(k)[0] for k in ks])
 def reject(e,msg):
  if active[e]:
   active[e]=False;fail[e]=msg;end[e]=int(mode[e]) if phase!="start" else -1
 phase='start'
 for e,p in enumerate(poses):
  if invalid[e] or max(p['base_mm'],p['lift_mm'],p['mount_mm'],p['link_mm'])>=1 or p['angle_deg']>=.5 or p['q_rad']>=np.radians(.5):reject(e,'station')
  if np.max(np.linalg.norm(init[e,:,:3]-before[e,:,:3],axis=1))>.003 or tilt(init[e]).max()>1.:reject(e,'unstable_start')
 buf=torch.empty((12,N*512),device='cuda');idsbuf=torch.empty_like(buf,dtype=torch.int64)
 meta=torch.empty((12,2,len(sids)),dtype=torch.int32,device='cuda')
 qorig=arr(rt)
 held=np.zeros(N,bool);count=np.zeros(N,int)
 hist=collections.defaultdict(list)
 image=[];tim=[];extr=[]
 print('PICK_START',dest.name,ks,len(actions),round(time.monotonic()-ts,1),flush=True)
 passed=np.zeros(N,bool);atgoal=np.zeros(N,int)
 onset=np.array([0 if j['fault']=='ood' else -1 for j in jobs])
 refs=[vision88.Ref(book88,j) for j in jj]
 for e,r in enumerate(refs):r.change_x=jobs[e].get('station_x',0.);r.station_change=jobs[e].get("lateral_station",0.)
 prior=np.stack([r.nom for r in refs])
 for t,phase in enumerate(labels):
  if t and not active.any():break
  if (run/'stop').exists() or (here/'PAUSE').exists():raise InterruptedError('operator')
  count+=active
  def joint16():
   return np.stack([mapper.from_dofs(x) for x in arr(arm.get_dof_positions())[:,ix]])
  hist['state'].append(joint16())
  if t==0:
   np.testing.assert_array_equal(hist['state'][0],np.broadcast_to(hist['state'][0][0],(N,16)))
   np.testing.assert_allclose(hist['state'][0],np.broadcast_to(READY_Q16,(N,16)),atol=2.e-7,rtol=0)
  if (run.parent/'PAUSE').exists() or (wb/'PAUSE').exists() or (wb.parent/'split88_1226/pause4090').exists():raise InterruptedError('paused')
  rgb,mm,mats,_=stream88(jj,first=t==0,measure=False)
  extr.append(mats)
  if t%10==0:hist['rgb10'].append(rgb)
  measured=hist['state'][-1][:,:8]
  if t==0:
   registration=[r.register(rgb[e,0],mm[e,0]) for e,r in enumerate(refs)]
   delta=np.stack([v[0] for v in registration])
   geom=predict_landmarks(ck88['geometry'],np.stack([r.canonical for r in refs]))
   servo=ctrl88.Drive(last,geom,shift88,np.array([r.nom[0]-r.origin[0] for r in refs]),delta,
      np.array([v[1] for v in registration]),batch['recover'],np.array([r.h for r in refs]),np.array([j.get('height_search',False) for j in jobs]))
   servo.neutral=batch['tag'].startswith('zero')
   print('NEUTRAL_DIT_RESIDUAL',servo.neutral,flush=True)
   np.savez_compressed(dest/'stations.npz',original=before,settled=init,shift=shift88,root=start_world,standby=ready,standby_links=ready_links,delta=delta,geom=geom)
   print('SOLVE',servo.fault,np.round(servo.short*1000),flush=True)
  if t in [26,50,67]:
   for e in np.where(active)[0]:
    servo.check_target(e,*refs[e].register(rgb[e,0],mm[e,0],small=servo.delta[e]))
  for e in np.where(active & (servo.stage==ctrl88.BRAKE) & (servo.age==5))[0]:
   servo.reobserve(e,*refs[e].register(rgb[e,0],mm[e,0],small=servo.delta[e]))
  centres=prior+np.c_[servo.delta,np.zeros(N)]
  for e in np.where(((servo.stage>=3)&(servo.stage<=6))|(servo.stage==ctrl88.UNLOAD))[0]:
   anchor=servo.finish[e] if servo.retreat_at[e]>=0 else measured[e,:7]
   centres[e]+=ctrl88.met(anchor)-ctrl88.met(servo.close_ref[e])
  eye=vision88.segment(refs,rgb,mm,mats,centres)
  image.append(eye);tim.append(t)
  if t>=5 and (t-5)%4:image[t-5]=None
  pixels=((eye[:,1::2]>0)&(eye[:,::2]>0)).sum((2,3))
  hist['pixel_counts'].append(pixels);hist['tracked'].append(centres)
  if t%STRIDE==0 or servo.refresh_next:
   if servo.refresh_next:servo.chunk=None
   servo.refresh(policy88(image,hist['state'],hist['finger_feedback']))
  previous=hist['finger_feedback'][-1] if t else np.zeros((N,12,2),'f')
  last,proposal,mode=servo.issue(measured,previous,pixels)
  actuator=last.copy()
  for e in np.where(active)[0]:
   if mode[e]==ctrl88.FAIL:reject(e,servo.fault[e]);continue
   if not t and pixels[e,0]<32:reject(e,'empty_head')
   # Independent actuator disturbances. The controller only sees resulting sensor readings.
   f=jobs[e]['fault']
   if onset[e]<0 and ((f=='empty' and mode[e]==1) or (f=='slip' and mode[e]==3 and servo.age[e]>=4)):
    onset[e]=t
   if onset[e]>=0 and ((f=='empty' and t-onset[e]<15) or (f=='slip' and t-onset[e]<3)):
    actuator[e,7]=.1
  hist['actuator'].append(actuator)
  hist['mode'].append(mode)
  hist['raw_policy'].append(proposal)
  actions[t]=last
  drive88=arr(cmds[t-1] if t else tgt)
  for lane in np.where(active)[0]:
   q88=READY_Q16.copy();q88[:8]=actuator[lane]
   drive88[lane]=target(q88,lvs[lane])
  cmds[t].copy_(cuda(drive88))
  hist['issued_dofs'].append(arr(cmds[t]))
  prev=cmds[t-1] if t else tgt
  drive=torch.lerp(prev[None],cmds[t:t+1],torch.arange(1,13,device='cuda').reshape(12,1,1)/12.)
  newtray=park.copy()
  ports=(mode==ctrl88.UNLOAD)
  for e in np.where(ports)[0]:
   age=servo.age[e]
   newtray[e,2]+=(servo.target_height[e]-.007-.210)*ctrl88.smooth(age/15.)
   newtray[e,1]-=.442*ctrl88.smooth((age-15)/25.)
  change_tray=bool(ports.any())
  nexttray=cuda(newtray)
  rack=torch.lerp(prevtray[None],nexttray[None],torch.arange(1,13,device='cuda').reshape(12,1,1)/12.)
  prevtray=nexttray
  for z in range(12):
   if change_tray:tray.set_transforms(rack[z],ai)
   arm.set_dof_position_targets(drive[z],ai)
   sim.step(steps=1)
   f,_,_,_,cnt,ind,ids=cv.get_raw_contact_data(1/240)
   meta[z,0].copy_(cnt);meta[z,1].copy_(ind)
   buf[z].copy_(f[:,0]);idsbuf[z].copy_(ids)
  rec=arr(tray.get_transforms())[:,:3]-offsets
  assert np.max(np.abs(rec+offsets-newtray[:,:3]))<.0002
  hist['receiver'].append(rec)
  hist['release_age'].append(np.where(ports,servo.age,-1))
  posesnow=arr(stock());qnow=arr(arm.get_dof_positions())
  cart=arr(arm.get_root_transforms())
  assert np.isfinite(posesnow).all() and np.isfinite(qnow).all()
  me=posesnow[ii,jj];phi=tilt(posesnow);phi[~non]=0
  disp=np.linalg.norm(posesnow[:,:,:3]-init[:,:,:3],axis=2);disp[~non]=0
  shift=np.linalg.norm(cart[:,:3]-qorig[:,:3],axis=1)
  points=corners@R.from_quat(me[:,3:]).as_matrix().transpose(0,2,1)+me[:,None,:3]
  gap=.3941723-points[:,:,0].max(1)
  wrist_a=np.degrees(np.arccos(np.clip(hand_up()[:,2],-1,1)))
  m=arr(meta)
  touch=np.zeros((N,12),np.int8)
  contact=np.zeros((N,12,2),np.float32)
  fingers=np.zeros_like(contact)
  a,b=np.where(m[:,0]>0)
  if len(a):
   assert m[:,0].sum(axis=1).max()<N*512
   F=arr(buf);I=arr(idsbuf)
   for z,sen in zip(a,b):
    e=se[sen]
    if not active[e]:continue
    l=int(m[z,1,sen]);h=l+int(m[z,0,sen]);assert 0<=l<h<=N*512
    name=sn[sen];force=float(abs(F[z,l:h]).sum());assert np.isfinite(force)
    if name in ('left_gripper_link1','left_gripper_link2'):fingers[e,z,int(name[-1])-1]=force
    for obj in set(I[z,l:h].tolist()):
     if obj==who[e] and name in ('left_gripper_link1','left_gripper_link2'):
      finger=int(name[-1])-1
      if force>0.01:touch[e,z]|=1<<finger
      contact[e,z,finger]=force
      if force>50:reject(e,'force')
     else:
      events[e].append([t,name,str(PT.intToSdfPath(obj)) if obj else 'static',force])
      reject(e,'nonfinger' if obj==who[e] else 'collision')
  hist['finger_feedback'].append(fingers)
  both=np.sum(touch==3,axis=1)
  held|=(both>=6)
  ang=tilt(me);dz=me[:,2]-init[ii,jj,2]
  errdeg=np.degrees(np.max(abs(qnow[:,np.array(ix)[mapper.arm[:7]]]-servo.finish),axis=1))
  for name,v in dict(post=joint16(),object_pose=me,cart=cart[:,:3]-qorig[:,:3],lift=qnow[:,lift],delta=dz,
         clearance=gap,force=contact,contact=touch,both=both,hand_deg=errdeg,wrist_deg=wrist_a,tilt_deg=ang,
         other_disp=disp.max(1),other_deg=phi.max(1),nearest_disturbed=disp.argmax(1)).items():
   hist[name].append(v.copy())
  joint16_cache=hist['post'][-1]
  for e in np.where(active)[0]:
   if disp[e].max()>.003 or phi[e].max()>1:reject(e,'neighbour')
   if shift[e]>.005 or abs(qnow[e,lift]-lvs[e])>.002:reject(e,'platform')
   if mode[e] in (4,5,6) and both[e]<6:reject(e,'lost')
   if ang[e]>12 or dz[e]<-.005:reject(e,'tip')
   if mode[e] in (4,5,6) and dz[e]<.009:reject(e,'no_lift')
   if active[e] and mode[e]==6:
    ok=gap[e]>=.017 and errdeg[e]<=.5 and wrist_a[e]<=5 and ang[e]<=8 and both[e]>=6 and pixels[e].min()>0
    atgoal[e]=atgoal[e]+1 if ok else 0
    if atgoal[e]>=6:presented[e]=True
    elif servo.age[e]>=20:reject(e,'final_visibility' if pixels[e].min()==0 else 'handoff_pose')
   if active[e] and mode[e]==ctrl88.UNLOAD:
    age=servo.age[e]
    if not presented[e]:reject(e,'handoff_pose')
    if age<43 and both[e]<6:reject(e,'premature_release')
    if age>=53:
     dr=me[e,:3]-rec[e]
     live_ok=pixels[e].max()>=5 and servo.dropped[e] and joint16_cache[e,7]>.092 and not np.any(touch[e]) and fingers[e].max()<.05
     stable=live_ok and abs(dr[0])<.068 and abs(dr[1])<.086 and abs(dr[2]-.007)<.005 and ang[e]<8. and np.linalg.norm(me[e,:3]-previous_obj[e])<.0008
     steady[e]=steady[e]+1 if stable else 0
     if steady[e]>=10:
      delivered[e]=True;passed[e]=True;active[e]=False
     elif age>=73:reject(e,'delivery_tracking' if pixels[e].max()<5 else ('unstable_delivery' if live_ok else 'release_blocked'))
  previous_obj=me[:,:3].copy()
  grasped|=active & (both>=6)
  extracted|=active & (both>=6) & (gap>=.017) & (dz>=.009)
  if t+1<len(labels):
   for e in np.where((~active)&(count==t+1))[0]:cmds[t+1:,e]=cmds[t,e].clone() if t else cuda(qnow[e])
  if t%20==0:
   dump(dest/'monitor.json',dict(t=t,mode=mode.tolist(),done=passed.tolist(),active=active.tolist(),reasons=fail,grasped=grasped.tolist(),extracted=extracted.tolist(),injection=onset.tolist(),trace=servo.events,dt=time.monotonic()-ts))
  if t%40==0:print('FRAME',t,phase,int(active.sum()),fail,round(time.monotonic()-ts,2),flush=True)
 out={k:np.asarray(v) for k,v in hist.items()}
 for e in np.where(active)[0]:reject(e,'timeout')
 executed=actions[:len(hist['post']),:,:7]
 if len(executed)>1:assert abs(np.diff(executed,axis=0)).max()*20<=.901
 if len(executed)>2:assert abs(np.diff(executed,axis=0,n=2)).max()*400<=2.51
 records=[]
 for e,j in enumerate(jobs):
  n=int(count[e])
  r=dict(**j,env=int(e),ok=bool(passed[e]),reason=fail[e],presented=bool(presented[e]),delivered=bool(delivered[e]),steady=int(steady[e]),phase=end[e] if fail[e] else 'delivered',events=events[e][:3],frames=n,
    trace=[ev for ev in servo.events[e] if ev[0]<n],retry=sum(ev[0]<n and ev[1]=='retry' for ev in servo.events[e]),injection=int(onset[e]),identity=float(registration[e][1]),
    error_mm=float(np.linalg.norm(delta[e]-ofs[e])*1000),short_mm=float(servo.short[e]*1000),checks=int(servo.confirm[e]))
  if n:
   for nm in ('delta','force','hand_deg','wrist_deg','tilt_deg','clearance','other_disp','other_deg','both'):
    v=out[nm][:n,e]
    r[nm]=[float(v.min()),float(v.max()),float(v[-1].max())]
  def first_hit(mask):
   seen=np.flatnonzero(mask[:n])
   return int(seen[0]) if len(seen) else None
  if n:
   r.update(first_grip=first_hit(out['both'][:,e]>=6),
            first_clear=first_hit((out['both'][:,e]>=6)&(out['clearance'][:,e]>=.017)&(out['delta'][:,e]>=.009)),
            first_tracking_error=first_hit(np.max(abs(out['post'][:,e,:7]-executed[:,e]),axis=1)>np.deg2rad(.5)))
  r.update(grasped=bool(grasped[e]),extracted=bool(extracted[e]))
  if n:
   r['controller_onsets']=[first_hit(out['mode'][:,e]>=i) for i in range(1,7)]
   r['end_error_deg']=float(out['hand_deg'][max(0,n-6):n,e].max())
   r['end_tilt_deg']=float(out['tilt_deg'][max(0,n-6):n,e].max())
   r['peak_force_N']=float(out['force'][:n,e].max())
  r['attempts']=1+r['retry']
  r['outcome']=('first','second','third')[r['retry']] if r['ok'] else 'failed'
  records.append(r)
 out.update(labels=labels[:len(hist['post'])],action=actions[:len(hist['post'])],count=count,offsets=ofs,goal=servo.finish,start_stock=init,
   frame_index=tim,camera_world=extr,obs=np.asarray(image[::4]),obs_stride=4,sku=ks,seed=[x['seed'] for x in jobs],scale=[j['scale'] for j in jobs])
 fp=dest/'motion.npz'
 np.savez_compressed(fp,**out)
 dump(dest/'results.json',dict(tag=batch['tag'],policy_sha=batch['weights'],physics_hz=240,control_hz=20,stage=sha(source),collector=batch['sha'],worker=idx,stream=stream,elapsed=time.monotonic()-ts,sha=sha(fp),rows=records))
 print('SAVED',dest.name,round(time.monotonic()-ts,2),[(r['sku'],r['ok'],r['phase'],r['reason']) for r in records],flush=True)
 return records
wb=home/'watch12'
assert N==len(batch['groups'][0]) and card==2 and sha(source)==batch['scene']
assert sha(wb/'dex_net.py')==batch['upstream']
packdir=run.parent
for fn88,cert88 in batch['components'].items():assert sha(packdir/fn88)==cert88,fn88
sys.path[:0]=[str(packdir),str(packdir.parent)]
import motion as ctrl88,vision as vision88
assert ctrl88.__file__==str(packdir/'motion.py')
STRIDE=ctrl88.STRIDE
exec(compile((packdir/'eyes2.py').read_text(),'eyes2.py','exec'),globals())
src88=(here/'main88.py').read_text().split('def posecheck')[1].split('def validate')[0]
src88=src88.replace('(ks,rt,targets):','(ks,rt,targets,shift88):').replace('np.array(ks)*3,:3]','np.array(ks)*3,:3].copy();origins[:,:2]+=shift88')
exec('def verify_station'+src88,globals())
assert sha(packdir/'tray_worker.py')==batch['components']['tray_worker.py']
book88=vision88.catalogue()
idann.detach([prod.path])
from keypose9 import predict as predict_landmarks
assert sha(packdir.parent/'keypose9.py')==batch['keypose']
from history9 import infer_fn
weights88=packdir.parent/batch['stage']/'final.pt'
assert sha(weights88)==batch['weights']
ck88=torch.load(weights88,map_location='cpu',weights_only=True)
assert ck88['contract']['adapter']==batch['adapter'] and ck88['contract']['protocol']==batch['protocol']
policy88=infer_fn(ck88,'cuda')
for bn88,jobs88 in enumerate(batch['groups']):
 if (run/'stop').exists() or (wb/'PAUSE').exists():raise InterruptedError('paused')
 dest88=run/f'trial_{bn88:03}'
 dest88.mkdir()
 collect(jobs88,dest88,stream=True)
print('CLOSED_LOOP_DONE',len(batch['groups']),flush=True)