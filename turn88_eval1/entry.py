from broad_side96 import broad_side
# Kinematic links are looked up by name, the sensor order is checked, never assumed.
sensors=[p+'/dual_nero/'+n for p in paths for n in links if n.startswith(('left_','right_'))]
cv=sv.create_rigid_contact_view(sensors,max_contact_data_count=N*512)
sids=list(cv.sensor_paths)
assert set(sensors)==set(sids),(len(sensors),len(sids),set(sensors)-set(sids))
se=np.array([int(p.split('/')[2][1:]) for p in sids]);sn=[p.split('/')[-1] for p in sids]
def tilt(x):return np.rad2deg(np.arccos(np.clip(1-2*(x[...,3]**2+x[...,4]**2),-1,1)))
def check_report():
 assert arm.get_dof_positions().device.type=='cuda'
 f,pt,normal,sep,counts,inds,ids=cv.get_raw_contact_data(1/240)
 assert counts.is_cuda and ids.is_cuda
 print('CONTACT_STREAM',len(sids),counts.shape,ids.dtype)
check_report()
def initial(ks,seeds):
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
 rt,targets=setarm(ys,lvs);setstock(cuda(poses))
 sim.step(steps=175)
 pos=posecheck(ks,rt,targets)
 state=arr(stock())
 return ys,lvs,rt,targets,state,np.array(dims),types,pos
if mode=='capture':exec(compile((here/'capture.py').read_text(),str(here/'capture.py'),'exec'),globals())
elif mode=='audit':exec(compile((here/'audit.py').read_text(),str(here/'audit.py'),'exec'),globals())
elif mode=='support':exec(compile((here/'support.py').read_text(),str(here/'support.py'),'exec'),globals())
elif mode=='depth':
 for b in range(3):
  ks=list(range(12*b,12*(b+1)))
  initial(ks,[817700+k for k in ks])
  x=observe(ks,True)
  np.save(run/f'test{b}.npy',x)
 print('DONE_DEPTH',flush=True)
else:
 exec(compile((here/'train.py').read_text(),str(here/'train.py'),'exec'),globals())
