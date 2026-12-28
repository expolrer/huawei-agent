def bearing(q):
 v=R.from_quat(q).apply([0.,0.,1.])
 return float(np.degrees(np.arctan2(-v[0],v[1])))
def yaw_gap88(a,b):return abs((a-b+180)%360-180)
def mix_pose(poses,e,k,seed):
 block=(int(seed)-476100000)//36
 # Each SKU retains its original control sample. The other lane receives a different yaw.
 if ((block+k+block//2)%2)==0:return 'control'
 rng=np.random.default_rng(seed+371193)
 near=float(rng.uniform(4.,12.5))
 side=1 if rng.integers(2) else -1
 rev=(k+block//2)%2==0
 aim=(180 if rev else 0)+side*near
 if k in (33,34):
  d=float(rng.uniform(7.,25.))
  aim=(1 if k==33 else -1)*d+(180 if rev else 0)
 i=k*3;pose=poses[e,i].copy()
 b=np.asarray([o['bounds'] for o in items])
 half=(b[:,1]-b[:,0])/2
 mat=R.from_quat(poses[e,:,3:]).as_matrix()
 xyz=poses[e,:,:3]
 mids=xyz+np.einsum('nij,nj->ni',mat,b.mean(1))
 spans=np.einsum('nij,nj->ni',abs(mat),half)

 for ang in [aim,aim*.95 if not rev else aim+(180-aim)*.25]:
   q=pose
   old=R.from_quat(q[3:]);mid=q[:3]+old.apply(b[i].mean(0))
   rot=R.from_euler('z',ang-bearing(q[3:]),degrees=True)*old
   size=abs(rot.as_matrix())@half[i]
   # Screen conservatively against all 107 neighbours, without changing the robot station.
   shifts=np.asarray([(x,y,0) for x in np.arange(0,-.061,-.002) for y in [0,.006,-.006,.012,-.012,.022,-.022,.032,-.032]])
   if k in (33,34):shifts=np.asarray([(x,y,0) for x in np.arange(0,-.041,-.002) for y in np.arange(-.07,.071,.002)])
   centers=mid+shifts
   gaps=(abs(centers[:,None]-mids)-size-spans).max(2)
   gaps[:,i]=1
   if k in (33,34):
    mat1=rot.as_matrix()
    for n in np.flatnonzero(gaps.min(0)<.006):
     axes=np.vstack((mat1.T,mat[n].T,np.cross(mat1.T[:,None],mat[n].T).reshape(-1,3)))
     axes=axes[np.linalg.norm(axes,axis=1)>1e-5];axes/=np.linalg.norm(axes,axis=1)[:,None]
     gaps[:,n]=(abs((centers-mids[n])@axes.T)-abs(axes@mat1)@half[i]-abs(axes@mat[n])@half[n]).max(1)
   gap=gaps.min(1)
   legal=(gap>.004)&(centers[:,0]>.413)&(abs(centers[:,1])+size[1]<1.26)
   if not legal.any():continue
   m=int(np.argmin(np.where(legal,np.linalg.norm(shifts,axis=1),1.)))
   q2=np.r_[centers[m]-rot.apply(b[i].mean(0)),rot.as_quat()]
   assert yaw_gap88(ang,bearing(q2[3:]))<1e-4
   poses[e,i]=q2
   return ('reverse' if rev else 'diagonal')
 return 'infeasible_control'
def initial_mix(ks,seeds):
 ys,lvs=config(ks)
 sel=np.arange(N),np.array(ks)*3
 poses=arr(start)
 dims=[];types=[]
 for e,(k,seed) in enumerate(zip(ks,seeds)):
  idx=k*3;o=items[idx]
  bounds=np.array(o['bounds']);sx,sy,h=bounds[1]-bounds[0];w=min(sx,sy);th=max(sx,sy)
  rng=np.random.default_rng(seed)
  if k in (0,33,34,35):
   from side_v02 import placement
   poses[e,idx]=placement(o,k,seed);types.append('support')
  elif k in (28,30,31,32):
   pose,w,th=broad_side(o,rng)
   poses[e,idx]=pose[[0,1,2,4,5,6,3]];types.append('broad')
  else:
   rot=rz(rng.uniform(-.045,.045))@rx(-np.pi/2)@rz(np.pi*.5 if sx>sy else 0.)
   poses[e,idx,:3]=np.array([.455+rng.uniform(-.003,.003),ys[e]+rng.uniform(-.005,.005),.183+lvs[e]+th/2])-rot@bounds.mean(axis=0)
   poses[e,idx,3:]=Rot.from_matrix(rot).as_quat();types.append('side')
  dims.append((h,w,th))
  types[-1]=mix_pose(poses,e,k,seed)
 rt,targets=setarm(ys,lvs);setstock(cuda(poses))
 sim.step(steps=175)
 pos=posecheck(ks,rt,targets)
 state=arr(stock())
 for e,k in enumerate(ks):
  non=np.arange(108)!=k*3
  pos[e]['heading']=bearing(state[e,k*3,3:])
  pos[e]['planned_heading']=bearing(poses[e,k*3,3:])
  pos[e]['other_mm']=float(1000*np.linalg.norm(state[e,non,:3]-poses[e,non,:3],axis=1).max())
  pos[e]['other_deg']=float(tilt(state[e,non]).max())
 return ys,lvs,rt,targets,state,np.array(dims),types,pos
def rollout(ks,seeds,net,value,dest,test=False,keep=False):
 dest.mkdir(exist_ok=True)
 stamp=time.monotonic()
 cam_stats.clear()
 runtime88=collections.Counter()
 ys,lvs,rt,targets,initials,dims,types,pcheck=initial_mix(ks,seeds)
 print('INIT',dest,round(time.monotonic()-stamp,2),flush=True)
 ii=np.arange(N);jj=np.asarray(ks)*3
 origin=initials[ii,jj,:3]
 goals=np.column_stack((np.full(N,.491),ys,.18+lvs))
 runtime88['reset_s']=tic88()-stamp
 first=observe(ks,True)
 # The only sensory tensors passed to either network are optical depth in mm and a binary mask.
 assert first.shape==(N,4,72,96) and np.isin(first[:,1::2],[0,1]).all()
 x0=live_cuda88
 labels=np.repeat(spec['phases'],spec['lengths']).tolist()
 L=np.full(N,len(labels),int)
 nsteps=len(labels)+30
 starts={int(b):j for j,b in enumerate(np.r_[0,np.cumsum(spec['lengths'])[:-1]])}
 drives=targets[None].expand(nsteps*8,-1,-1).clone()
 last=arr(targets);samples=[]
 def decide(t,b):
  nonlocal last
  live=observe(ks,False) if t else first
  eye_stats=visibility(ks,live,arr(stock())[ii,jj],cam_mats)
  live_t=live_cuda88
  step=torch.full((N,),t,device='cuda',dtype=torch.long)
  with torch.no_grad():
   means=net(x0,live_t,step)
   vals=value(x0,live_t,step)
   dist=torch.distributions.Normal(means,net.sigma)
   raw=means if test else dist.sample()
   logp=dist.log_prob(raw).sum(1)
   cmd=arr(net.limit(raw))
   if not np.isfinite(cmd).all():raise RuntimeError('nonfinite goals')
  length=spec['lengths'][t]*8
  nxt=last.copy()
  for e in np.where(active)[0]:
   q=READY_Q16.copy();q[:8]=cmd[e]
   nxt[e]=target(q,lvs[e])
  a=np.arange(1,length+1,dtype=np.float32)[:,None,None]/length
  interp=last[None]+a*a*(3-2*a)*(nxt-last)[None]
  which=torch.as_tensor(np.where(active)[0],device='cuda',dtype=torch.long)
  drives[b*8:b*8+length,which]=cuda(interp)[:,which]
  if t==K-1:drives[b*8+length:,which]=cuda(nxt)[which].unsqueeze(0)
  last=nxt
  samples.append(dict(obs=live,views=eye_stats,used=active.copy(),raw=arr(raw),mean=arr(means),action=cmd,logp=arr(logp),value=arr(vals)))
 target_id=[int(PT.sdfPathToInt(p+'/Stock/sku_%03d'%j)) for p,j in zip(paths,jj)]
 base=arr(rt)[:,:3];home_stock=arr(start)
 non=np.ones((N,108),dtype=bool);non[ii,jj]=False
 tilts=tilt(initials[ii,jj])
 failed=['']*N;active=np.ones(N,bool);done=np.zeros(N,bool)
 used=np.zeros(N,int);phase=['reset']*N
 final=initials[ii,jj].copy();released=final.copy()
 grip=np.zeros(N,bool);touch=grip.copy()
 peak,drift,disturb,base_d,lifted,axismax=np.zeros((6,N),float)
 turn_signed=np.zeros(N,float);cap_align=np.zeros(N,float)
 with torch.no_grad(): prob_rev=arr(net.probability(x0))
 wrist_deg=np.full(N,180.)
 up_hold=np.zeros(N); mouth_release=np.full(N,180.)
 worst_hand=np.zeros(N);up_count=np.zeros(N,int)
 near=np.full(N,.5)
 contacts=[set() for e in ii]
 for e,pp in enumerate(pcheck):
  if not 68<tilts[e]<112 or origin[e,2]<goals[e,2]-.01:failed[e]='invalid_start'
  if max(pp['link_mm'],pp['base_mm'],pp['lift_mm'],pp['mount_mm'])>=1 or pp['angle_deg']>=.5 or pp['q_rad']>=np.radians(.5):failed[e]='initial_pose'
  if not failed[e] and first[e,1].sum()<32:failed[e]='no_target_mask'
  if pp['other_mm']>3 or pp['other_deg']>1:failed[e]='unstable_neighbour_start'
  if failed[e]:active[e]=False
 dump(dest/'initial.json',pcheck)
 dump(dest/'settled.json',[dict(sku=int(ks[e]),tilt=float(tilts[e]),start=initials[e,jj[e]].tolist(),goal=goals[e].tolist(),failure=failed[e]) for e in ii])
 print('PLACEMENT',[(ks[e],why) for e,why in enumerate(failed) if why],flush=True)
 trace=[];jtrace=[];ctrace=[]
 shape88=PhaseReward(N,spec['lengths'],labels,stat.get('next_reward',DEFAULT))
 contact_ticks88=np.zeros(N,int)
 transport_ticks88=np.zeros(N,int)
 forcebuf=torch.empty((8,N*512),device='cuda');idbuf=torch.empty((8,N*512),device='cuda',dtype=torch.int64)
 meta=torch.empty((8,2,len(sids)),dtype=torch.int32,device='cuda')
 def step8(b):
  for z in range(8):
   arm.set_dof_position_targets(drives[8*b+z],ai)
   sim.step(steps=1)
   f,_,_,_,cnt,idx,who=cv.get_raw_contact_data(1/240)
   meta[z,0].copy_(cnt);meta[z,1].copy_(idx)
   forcebuf[z].copy_(f[:,0]);idbuf[z].copy_(who)
  return arr(meta)
 def freeze(e,b):
  # Clamp to the measured configuration at first violation; never complete a rejected path.
  q=arm.get_dof_positions()[e].clone()
  if 8*b<len(drives):drives[b*8:,e]=q
 for e in np.where(~active)[0]:drives[:,e]=targets[e]
 print('START_MOTION',L.min(),L.max(),round(time.monotonic()-stamp,2),flush=True)
 for b in range(nsteps):
  if not active.any():break
  if b in starts:
   s88=tic88();decide(starts[b],b);runtime88['decision_with_live_s']+=tic88()-s88
  s88=tic88();m=step8(b);runtime88['physics8_s']+=tic88()-s88;runtime88['substeps']+=8
  s88=tic88()
  poses=arr(stock());qv=arr(arm.get_dof_positions());cart=arr(arm.get_root_transforms())[:,:3]
  if not (np.isfinite(poses).all() and np.isfinite(qv).all() and np.isfinite(cart).all()):raise ValueError('nonfinite pose')
  me=poses[ii,jj]
  trace.append(me);jtrace.append(qv);ctrace.append(cart-base)
  phi=tilt(poses)
  hand=hand_up()
  h_angle=np.degrees(np.arccos(hand[:,2].clip(-1.,1.)))
  if b+1>=sum(spec['lengths'][:max(i for i,p in enumerate(spec['phases']) if p=='place')+1]):
   wrist_deg[active]=h_angle[active]
   worst_hand[active]=np.maximum(worst_hand[active],h_angle[active])
   up_count[active]+=1
   up_hold[active]+=np.exp(-(h_angle[active]/9.)**2-(phi[ii,jj][active]/12.)**2)
  if b+1==sum(spec['lengths'][:max(i for i,p in enumerate(spec['phases']) if p=='release')+1]):
   mouth_release[active]=phi[ii,jj][active]
  disp=np.linalg.norm(poses[:,:,:3]-home_stock[:,:,:3],axis=2)
  phi[~non]=0;disp[~non]=0
  base_d[active]=np.maximum(base_d[active],np.linalg.norm(cart-base,axis=1)[active])
  drift[active]=np.maximum(drift[active],disp.max(axis=1)[active])
  disturb[active]=np.maximum(disturb[active],phi.max(axis=1)[active])
  grasp=np.zeros(N,np.int8)
  both88=np.zeros((8,N),np.int8);before88=active.copy()
  zi,si=np.where(m[:,0]>0)
  if len(zi):
   if m[:,0].sum(axis=1).max()>=N*512:raise RuntimeError('contact capacity')
   forces=arr(forcebuf);ids=arr(idbuf)
   for z,sen in zip(zi,si):
    e=se[sen]
    if not active[e]:continue
    f=int(m[z,1,sen]);g=f+int(m[z,0,sen]);assert 0<=f<g<=N*512
    link=sn[sen];force=float(np.abs(forces[z,f:g]).sum())
    assert math.isfinite(force)
    if 'gripper_link' in link:peak[e]=max(peak[e],force)
    for who in set(ids[z,f:g].tolist()):
     body=str(PT.intToSdfPath(who)) if who else 'static'
     contacts[e].add((link,body))
     if b>=L[e]:failed[e]='post_contact'
     elif who==target_id[e]:
      if force>.01:
       if link=='left_gripper_link1':both88[z,e]|=1
       if link=='left_gripper_link2':both88[z,e]|=2
      if link=='left_gripper_link1':grasp[e]|=1
      elif link=='left_gripper_link2':grasp[e]|=2
      else:failed[e]='nonfinger'
     else:failed[e]='self_contact' if '/dual_nero/' in body else 'other_contact'
  for e in np.where(active)[0]:
   used[e]=b+1
   phase[e]=labels[b] if b<L[e] else 'stand'
   final[e]=me[e]
   if b+1==L[e]:released[e]=me[e]
   touch[e]|=grasp[e]!=0
   if grasp[e]==3 and phase[e] in ('close','lift','clear','rise_clear','turn','insert','place'):grip[e]=True
   if base_d[e]>.005:failed[e]='cart_drift'
   if drift[e]>.003 or disturb[e]>1:failed[e]='neighbour'
   if me[e,2]<goals[e,2]-.07:failed[e]='fall'
   if peak[e]>50:failed[e]='force'
   axis=R.from_quat(me[e,3:]).as_matrix()[:,2];center=me[e,:3]+axis*dims[e,0]*.5
   if phase[e] in ('above','descend','align','close'):
    tcp=fk(qv[e,ix][mapper.arm][:7])[:3,3]+np.array([BASE_X,ys[e]-DY,lvs[e]])
    near[e]=min(near[e],np.linalg.norm(tcp-center))
   if grip[e]:
    if phase[e] in ('close','lift'):
     cap_align[e]=float(-fk(qv[e,ix][mapper.arm][:7])[:3,0]@axis)
    if phase[e] in ('turn','insert','place','release'):
     turn_signed[e]=float(axis[2])
    axismax[e]=max(axismax[e],axis[2]);lifted[e]=max(lifted[e],center[2]-goals[e,2]-dims[e,2]*.5)
   if failed[e]:
    active[e]=False;freeze(e,b+1)
   elif b+1==L[e]+30:
    done[e]=True;active[e]=False
  supported88=np.where((both88==3).sum(0)>=4,3,np.where(grasp!=0,1,0))
  if b<len(labels) and labels[b] in ('lift','clear','rise_clear','turn','insert','place'):
   contact_ticks88+=before88 & (supported88==3)
   transport_ticks88+=before88
  shape88.update(b,before88,supported88,grip,me[:,:3],goals,tilt(me),h_angle,peak,drift,disturb,cap_align,near,touch,lifted)
  if b+1 in starts or b+1==nsteps or not active.any():
   samples[-1]['progress']=shape88.phi.astype(np.float32).copy()
  if b%50==0:
   if abort.exists():raise RuntimeError("Peer aborted")
   check_log()
  runtime88['physics_checks_s']+=tic88()-s88
  if b%80==0:print('PROFILE',b,dict(runtime88),dict(cam_stats),flush=True)
  if b%80==0:print('MOTION',b,int(active.sum()),round(time.monotonic()-stamp,2),flush=True)
 err=np.linalg.norm(final[:,:3]-goals,axis=1)
 angle=tilt(final);motion=np.linalg.norm(final[:,:3]-released[:,:3],axis=1)
 rows=[];rewards=[]
 for e in ii:
  if not failed[e]:
   assert done[e]
   if not grip[e]:failed[e]='no_grasp'
   elif worst_hand[e]>8 or wrist_deg[e]>5:failed[e]='wrist_up'
   elif mouth_release[e]>8:failed[e]='release_angle'
   elif angle[e]>5 or err[e]>.015 or motion[e]>.002:failed[e]='pose'
  ok=not failed[e]
  visibility_path=np.array([a['views'][e] for a in samples if a['used'][e]])
  vis=visibility_path.mean(0) if len(visibility_path) else np.zeros((2,6))
  track=float((visibility_path[:,:,0]*.65+visibility_path[:,:,2]*.20).sum()/K) if len(visibility_path) else 0.
  reward=shape88.terminal(e,failed[e],ok,grip[e],err[e],angle[e],motion[e],up_hold[e]/max(1,up_count[e]),track)
  rewards.append(float(reward))
  rows.append(dict(slide_mm=float(shape88.slide_mm[e]),escape=float(shape88.escape[e]),brush=float(shape88.brush[e]),held_ticks=int(contact_ticks88[e]),carry_ticks=int(transport_ticks88[e]),dense=float(shape88.phi[e]),soft_force=float(shape88.pressure[e]),soft_neighbour=float(shape88.other[e]),track88=track,p_reverse=float(prob_rev[e]),mirrored=bool(prob_rev[e]>=.88),turn_signed=float(turn_signed[e]),cap_align=float(cap_align[e]),wrist_end_deg=float(wrist_deg[e]) if up_count[e] else None,wrist_max_deg=float(worst_hand[e]) if up_count[e] else None,mouth_release_deg=float(mouth_release[e]) if mouth_release[e]<180 else None,view_mean=vis.tolist(),sku=int(ks[e]),seed=int(seeds[e]),card=card,env=int(e),init=types[e],heading=pcheck[e]['heading'],planned=pcheck[e]['planned_heading'],mode='holdout' if test else 'train',phase=phase[e],success=ok,failure=failed[e],reward=float(reward),tilt0=float(tilts[e]),tilt=float(angle[e]),err_m=float(err[e]),motion_m=float(motion[e]),drift_m=float(drift[e]),neighbour_deg=float(disturb[e]),base_m=float(base_d[e]),peak_force_N=float(peak[e]),touch=bool(touch[e]),grip=bool(grip[e]),contacts=sorted(contacts[e])[:10],steps=int(used[e]),stand_s=1 if done[e] else 0,decisions=sum(int(a['used'][e]) for a in samples)))
 dump(dest/'trials.json',rows)
 if keep or test or any(r['success'] for r in rows):
  np.savez_compressed(dest/'motion.npz',quat='xyzw',actual=jtrace,target=trace,cart=ctrace,steps=used,goal=goals,origin=origin,dofs=names,sku=ks,seed=seeds)
 print('COMPLETE',dest.name,len(rows),sum(o['success'] for o in rows),collections.Counter(o['failure'] for o in rows),round(time.monotonic()-stamp,2),flush=True)
 if not samples:return rows,None
 buf={k:np.stack([a[k] for a in samples]) for k in samples[0]}
 inc=np.diff(buf['progress'],axis=0,prepend=np.zeros((1,N),np.float32))*buf['used']
 # Assign each visibility change to the action which produced the image.
 inc[:-1]+=(.65*buf['views'][1:,:,:,0]+.20*buf['views'][1:,:,:,2]).sum(-1)*(shape88.w['visibility']/K)*buf['used'][1:]
 for e in range(N):
  valid=np.where(buf['used'][:,e])[0]
  if len(valid):
   inc[valid[-1],e]+=rewards[e]-inc[:,e].sum()
   assert abs(inc[:,e].sum()-rewards[e])<1.e-4
 assert np.isfinite(inc).all() and (inc[~buf['used']]==0).all()
 buf['reward']=inc
 assert buf['used'].sum()==sum(r['decisions'] for r in rows)
 assert cam_stats['views']==len(samples)
 assert np.isin(buf['obs'][:,:,1::2],[0,1]).all()
 np.savez_compressed(dest/'policy_io.npz',**buf)
 dump(dest/'timing_profile.json',dict(timing=dict(runtime88),camera=dict(cam_stats),sec=tic88()-stamp,env=N,dt=sim.get_physics_dt(),control_segments=len(samples),steps=spec['lengths']))
 return rows,buf
