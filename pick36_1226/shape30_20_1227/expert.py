"""Fresh 36-product samples and independent, saved-command physical replay."""
import itertools
from path96 import solve,orientation
def shape(k):
 it=items[3*k]
 box=np.array(list(itertools.product(*np.array(it['bounds']).T)))
 rot=R.from_quat(np.roll(it['q'],-1)).as_matrix()
 return box,box@rot.T
def invgoal(pos,prev):
 q,dx,da=solve(np.array(pos)+[-BASE_X,DY,0.],orientation(1,-1),prev,reg=.003,n=36)
 if dx>.002 or da>.02:raise ValueError((pos,dx,da))
 return q
def path_for(ks,offset,jobs):
 q0=READY_Q16[:7]
 q1=invgoal([.182,.037,.18],q0)
 q2=invgoal([.302,0,.303],q1)
 hand=invgoal([.301,.074,.456],q2)
 paths=[]
 for e,k in enumerate(ks):
  prm=jobs[e].get('adj',{})
  local,box=shape(k)
  h=np.ptp(box[:,2])
  width=prm.get('width',np.ptp(box[:,1]))
  x=.491+offset[e,0]+prm.get('x',-.005)
  y=offset[e,1]+prm.get('y',0.)
  z=.18+prm.get('z',np.clip(.51*h,.07,.149))
  opening=min(.1,width+.025)
  clamp=max(.001,min(.090,width-prm.get('pinch',.033)))
  lift=prm.get('dz',.031)
  knots=[]
  last=q2
  def add(name,point,g,d):
   nonlocal last
   last=point if len(point)==7 else invgoal(point,last)
   knots.append((name,np.r_[last,g],d))
  add('prepare',q1,.025,1.)
  add('approach',q2,opening,.85)
  add('align',[.372,y,z],opening,.56)
  add('reach',[x,y,z],opening,.95)
  add('settle',last,opening,.15)
  add('close',last,clamp,.40)
  add('grip',last,clamp,.40)
  add('lift',[x,y,z+lift],clamp,.45)
  add('extract',[.389,y,z+lift],clamp,.72)
  add('clear',([.333,.040,z+lift] if z+lift>.396 else [.306,0,z+lift]),clamp,.67)
  add('handoff',hand,clamp,.84)
  add('hold',hand,clamp,.50)
  paths.append(knots)
 labels=[];acts=[];last=np.broadcast_to(READY_Q16[:8],(N,8))
 for group in zip(*paths):
  nm=group[0][0];nxt=np.stack([s[1] for s in group])
  mag=np.max(abs(nxt[:,:7]-last[:,:7]))
  n=math.ceil(20*max(group[0][-1],1.51*mag/.9,np.sqrt(6.05*mag/2.5)))
  w=np.arange(1,n+1)[:,None,None]/n
  acts.append(last+w*w*(3-2*w)*(nxt-last))
  labels.extend([nm]*n)
  last=nxt
 a=np.concatenate(acts)
 assert np.abs(np.diff(a[:,:,:7],axis=0)*20).max()<.901
 assert np.abs(np.diff(a[:,:,:7],n=2,axis=0)*400).max()<2.51
 return a,labels,hand
def collect(jobs,dest,stream=True):
 ts=time.monotonic()
 ks=[job['sku'] for job in jobs]
 assert len(ks)==N
 ii=np.arange(N);jj=np.array(ks)*3
 ys,lvs=config(ks)
 ofs=[]
 for j in jobs:
  y,x=np.random.default_rng(j['seed']).uniform(-1,1,2)*[.006,.002]*j['scale']
  ofs.append([x,y])
 ofs=np.array(ofs)
 actions,labels,hand=path_for(ks,ofs,jobs)
 if batch['tag']=='replay05':
  source_dir=here/batch['sources'][bnum]['folder']
  assert sha(source_dir/'motion.npz')==batch['sources'][bnum]['sha']
  with np.load(source_dir/'motion.npz',allow_pickle=False) as saved:
   for k,v in dict(action=actions,labels=labels,offsets=ofs,goal=hand,sku=ks,
                   seed=[j['seed'] for j in jobs],scale=[j['scale'] for j in jobs]).items():
    np.testing.assert_array_equal(saved[k],v)
   actions=saved['action'].copy()
 # Shift the full lane in depth; perturb the selected product laterally.
 before=arr(start)
 for e,j in enumerate(jj):
  before[e,j:j+3,0]+=ofs[e,0]
  before[e,j,1]+=ofs[e,1]
 # Preserve the original full-lane offsets; remove residual tilt from the prior settle.
 reset=before.copy()
 canonical=np.asarray([o['q'] for o in items],dtype=np.float32)[:,[1,2,3,0]]
 assert np.min(abs((reset[:,:,3:]*canonical).sum(-1)))>.99999
 reset[:,:,3:]=canonical
 reset[:,:,2]=np.array([.18+.4*o['level'] for o in items])
 rt,tgt=setarm(ys,lvs)
 setstock(cuda(reset))
 sim.step(steps=175)
 poses=posecheck(ks,rt,tgt);init=arr(stock())
 # Retain the settled readback; set both arms and fingers before the first observation.
 archived=arr(arm.get_dof_positions())
 for key,limit in [('mount_mm',1),('link_mm',1),('base_mm',1),('lift_mm',1),('angle_deg',.5),('q_rad',np.radians(.5))]:
  assert max(p[key] for p in poses)<limit
 rt,tgt=setarm(ys,lvs)
 sim.get_physics_simulation_view().update_articulations_kinematic()
 np.testing.assert_array_equal(arr(arm.get_dof_positions()),arr(tgt))
 np.testing.assert_array_equal(init,arr(stock()))
 poses=posecheck(ks,rt,tgt)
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
   active[e]=False;fail[e]=msg;end[e]=phase
 phase='start'
 for e,p in enumerate(poses):
  if max(p['base_mm'],p['lift_mm'],p['mount_mm'],p['link_mm'])>=1 or p['angle_deg']>=.5 or p['q_rad']>=np.radians(.5):reject(e,'station')
  if np.max(np.linalg.norm(init[e,:,:3]-before[e,:,:3],axis=1))>.003 or tilt(init[e]).max()>1.:reject(e,'unstable_start')
 buf=torch.empty((12,N*512),device='cuda');idsbuf=torch.empty_like(buf,dtype=torch.int64)
 meta=torch.empty((12,2,len(sids)),dtype=torch.int32,device='cuda')
 qorig=arr(rt)
 held=np.zeros(N,bool);count=np.zeros(N,int)
 hist=collections.defaultdict(list)
 image=[];tim=[];extr=[]
 print('PICK_START',dest.name,ks,len(actions),round(time.monotonic()-ts,1),flush=True)
 for t,phase in enumerate(labels):
  if not active.any():break
  if (run/'stop').exists() or ((here/'PAUSE').exists() or (run.parent/'PAUSE').exists() or (here.parent/'split88_1226/pause4090').exists()):raise InterruptedError('operator')
  if stream or t==0:
   eye=observe(ks,first=t==0)
   image.append(eye);tim.append(t)
   mats=cam_mats.reshape(2,N,4,4).transpose(1,0,2,3).copy()
   mats[:,:,:3,3]-=offsets[:,None]
   extr.append(mats)
   if t==0:
    for e in ii:
     if eye[e,1].sum()<32:reject(e,'empty_head')
  count+=active
  def joint16():
   return np.stack([mapper.from_dofs(x) for x in arr(arm.get_dof_positions())[:,ix]])
  hist['state'].append(joint16())
  if t==0:
   np.testing.assert_array_equal(hist['state'][0],np.broadcast_to(hist['state'][0][0],(N,16)))
   np.testing.assert_allclose(hist['state'][0],np.broadcast_to(READY_Q16,(N,16)),atol=2.e-7,rtol=0)
  if phase=='approach' and labels[t-1]=='prepare':
   np.savez_compressed(dest/'stations.npz',links=ref['links'],dof_names=names,
       original=before,reset=reset,settled=init,offsets=offsets,archived=archived,requested=arr(tgt),
       standby=ready,root=start_world,standby_links=ready_links,approach=arr(arm.get_dof_positions()),
       approach_root=arr(arm.get_root_transforms()),approach_links=link_sample(),approach_frame=t)
  prev=cmds[t-1] if t else tgt
  drive=torch.lerp(prev[None],cmds[t:t+1],torch.arange(1,13,device='cuda').reshape(12,1,1)/12.)
  for z in range(12):
   arm.set_dof_position_targets(drive[z],ai)
   sim.step(steps=1)
   f,_,_,_,cnt,ind,ids=cv.get_raw_contact_data(1/240)
   meta[z,0].copy_(cnt);meta[z,1].copy_(ind)
   buf[z].copy_(f[:,0]);idsbuf[z].copy_(ids)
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
  a,b=np.where(m[:,0]>0)
  if len(a):
   assert m[:,0].sum(axis=1).max()<N*512
   F=arr(buf);I=arr(idsbuf)
   for z,sen in zip(a,b):
    e=se[sen]
    if not active[e]:continue
    l=int(m[z,1,sen]);h=l+int(m[z,0,sen]);assert 0<=l<h<=N*512
    name=sn[sen];force=float(abs(F[z,l:h]).sum());assert np.isfinite(force)
    for obj in set(I[z,l:h].tolist()):
     if obj==who[e] and name in ('left_gripper_link1','left_gripper_link2'):
      finger=int(name[-1])-1
      if force>0.01:touch[e,z]|=1<<finger
      contact[e,z,finger]=force
      if force>50:reject(e,'force')
     else:
      events[e].append([t,name,str(PT.intToSdfPath(obj)) if obj else 'static',force])
      reject(e,'nonfinger' if obj==who[e] else 'collision')
  both=np.sum(touch==3,axis=1)
  held|=(both>=6)
  ang=tilt(me);dz=me[:,2]-init[ii,jj,2]
  errdeg=np.degrees(np.max(abs(qnow[:,np.array(ix)[mapper.arm[:7]]]-hand),axis=1))
  for name,v in dict(post=joint16(),object_pose=me,cart=cart[:,:3]-qorig[:,:3],lift=qnow[:,lift],delta=dz,
         clearance=gap,force=contact,contact=touch,both=both,hand_deg=errdeg,wrist_deg=wrist_a,tilt_deg=ang,
         other_disp=disp.max(1),other_deg=phi.max(1),nearest_disturbed=disp.argmax(1)).items():
   hist[name].append(v.copy())
  for e in np.where(active)[0]:
   if disp[e].max()>.003 or phi[e].max()>1:reject(e,'neighbour')
   if shift[e]>.005 or abs(qnow[e,lift]-lvs[e])>.002:reject(e,'platform')
   if phase in ('lift','extract','clear','handoff','hold') and both[e]<6:reject(e,'lost' if held[e] else 'no_grip')
   if ang[e]>12 or dz[e]<-.005:reject(e,'tip')
   if phase in ('extract','clear','handoff','hold') and dz[e]<.009 and gap[e]<.017:reject(e,'no_lift')
  if t+1<len(labels):
   for e in np.where((~active)&(count==t+1))[0]:cmds[t+1:,e]=cuda(qnow[e])
  if t%40==0:print('FRAME',t,phase,int(active.sum()),fail,round(time.monotonic()-ts,2),flush=True)
 out={k:np.asarray(v) for k,v in hist.items()}
 for e in np.where(active)[0]:
  if not (out['clearance'][-6:,e]>=.017).all():reject(e,'clearance')
  if out['hand_deg'][-6:,e].max()>.5:reject(e,'handoff_pose')
  if out['wrist_deg'][-6:,e].max()>5 or out['tilt_deg'][-6:,e].max()>8:reject(e,'up')
  if not (out['both'][-6:,e]>=6).all():reject(e,'handoff_grip')
  if stream and not any(v[e,3].any() for v in image):reject(e,'empty_wrist')
 records=[]
 for e,j in enumerate(jobs):
  n=int(count[e])
  r=dict(**j,env=e,ok=bool(active[e]),reason=fail[e],phase=end[e] or 'hold',events=events[e][:3],frames=n)
  if n:
   for nm in ('delta','force','hand_deg','wrist_deg','tilt_deg','clearance','other_disp','other_deg','both'):
    v=out[nm][:n,e]
    r[nm]=[float(v.min()),float(v.max()),float(v[-1].max())]
  records.append(r)
 out.update(labels=labels[:len(hist['post'])],action=actions[:len(hist['post'])],count=count,offsets=ofs,goal=hand,start_stock=init,
   frame_index=tim,camera_world=extr,obs=np.asarray(image),sku=ks,seed=[x['seed'] for x in jobs],scale=[j['scale'] for j in jobs])
 fp=dest/'motion.npz'
 np.savez_compressed(fp,**out)
 dump(dest/'results.json',dict(tag=batch['tag'],physics_hz=240,control_hz=20,stage=sha(source),collector=batch['sha'],worker=idx,stream=stream,elapsed=time.monotonic()-ts,sha=sha(fp),rows=records))
 print('SAVED',dest.name,round(time.monotonic()-ts,2),[(r['sku'],r['ok'],r['phase'],r['reason']) for r in records],flush=True)
 return records
import shutil
for bnum,jobs in enumerate(batch['groups']):
 dest=run/(batch['tag']+'_%03d'%bnum)
 if ((here/'PAUSE').exists() or (run.parent/'PAUSE').exists() or (here.parent/'split88_1226/pause4090').exists()) or (run/'stop').exists():break
 if (dest/'results.json').exists():
  prior=json.loads((dest/'results.json').read_bytes())
  assert prior['sha']==sha(dest/'motion.npz') and prior['collector']==batch['sha']
  assert [(r['scale'],r['id'],r['seed']) for r in prior['rows']]==[(j['scale'],j['id'],j['seed']) for j in jobs]
  continue
 if dest.exists():
  dest.rename(dest.with_name(dest.name+'.partial_'+str(time.time_ns())))
 if shutil.disk_usage(run).free < 35*2**30: raise RuntimeError('Insufficient disk')
 assert all(960000<=j['id']<975000 and j['sku'] in [0, 1, 3, 4, 5, 6, 7, 9, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31, 32] and j['seed']==2027200000+j['id'] and j['scale'] in (1,2) for j in jobs)
 dest.mkdir()
 collect(jobs,dest,stream=True)
