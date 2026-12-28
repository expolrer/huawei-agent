"""Only handle the missing force/tilt summaries of zero-frame rejections."""
import shutil
import numpy as np
from corpus05 import read, stage, sha, root, file


def verify(path,job,group):
 assert shutil.disk_usage(root).free>30*2**30
 folder=path.parent
 doc=read(path)
 assert doc['stage']==stage==job['scene'] and doc['stream'] and doc['collector']==job['sha']==sha(root/job['file'])
 assert doc['physics_hz']==240 and doc['control_hz']==20 and doc['sha']==sha(folder/'motion.npz')
 assert job['tag']==doc['tag'] and job['file']==file and doc['tag'] in ('corpus05','replay05')
 assert len(group)==len(doc['rows'])==8
 init=read(folder/'initial.json')
 with np.load(folder/'motion.npz',allow_pickle=False) as data:
  s={k:data[k] for k in data.files}
 t=len(s['labels'])
 assert s['obs'].shape==(t,8,4,144,192) and s['obs'].dtype==np.uint16
 assert np.array_equal(s['frame_index'],np.arange(t))
 assert s['obs'][:,:,1::2].max()==1
 ok=[]
 for e,j in enumerate(group):
  trial=doc['rows'][e]
  assert all(j[k]==trial[k] for k in j)
  k=j['sku'];n=trial['frames'];assert n==s['count'][e] and j['seed']==s['seed'][e] and k==s['sku'][e] and j['scale']==s['scale'][e]
  assert j['id']%36==k and j['seed']==2026150000+j['id']
  assert not j.get('padding') and 3600<=j['id']<4000
  nm='s%d_%03d'%(j['scale'],j['id'])
  result=dict(key=nm,variant=j['variant'],sku=k,seed=j['seed'],scale=j['scale'],id=j['id'],count=n,source=str(folder),ok=False,
     phase=trial['phase'],reason=trial['reason'])
  ok.append(result)
  if n==0:
   assert trial['ok'] is False and trial['phase']=='start' and trial['reason']=='unstable_start'
   assert 'force' not in trial and 'tilt_deg' not in trial
   assert trial['env']==e and init[e]['sku']==k and init[e]['env']==e
   result.update(peak_N=None,end_tilt=None,first_grip=None,first_loss=None,first_clear=None,
                 first_tracking_error=None,first_low=None,events=trial['events'],sha=doc['sha'])
   continue
  result.update(peak_N=trial['force'][1],end_tilt=trial['tilt_deg'][-1])
  lab=s['labels'][:n]
  carry=np.isin(lab,['lift','extract','clear','handoff','hold'])
  grip=s['both'][:n,e]>=6
  def first(mask):
   frames=np.flatnonzero(mask)
   return int(frames[0]) if len(frames) else None
  result.update(first_grip=first(grip),first_loss=first(carry & ~grip),
                first_clear=first(carry & grip & (s['clearance'][:n,e]>=.017)),
                first_tracking_error=first(np.max(abs(s['action'][:n,e,:7]-s['post'][:n,e,:7]),axis=1)>np.deg2rad(.5)),
                first_low=first(np.isin(lab,['extract','clear','handoff','hold']) & (s['delta'][:n,e]<.009)),
                events=trial['events'],sha=doc['sha'])
  if not trial['ok']:continue
  p=init[e];assert n==t and p['sku']==k and not trial['events']
  x={key:v[:,e] for key,v in s.items() if key not in ('labels','count','goal','start_stock','offsets','frame_index','seed','scale','sku')}
  obs=x['obs'];mask=obs[:,1::2];depth=obs[:,::2]
  assert all(np.isfinite(a).all() for a in x.values())
  assert np.array_equal(x['state'][1:],x['post'][:-1])
  assert max(p['mount_mm'],p['link_mm'],p['base_mm'],p['lift_mm'])<1 and p['angle_deg']<.5 and p['q_rad']<np.deg2rad(.5)
  assert x['force'].max()<=50 and x['other_disp'].max()<=.003 and x['other_deg'].max()<=1
  assert np.linalg.norm(x['cart'],axis=1).max()<=.005
  assert abs(x['lift']-x['lift'][0]).max()<.002
  assert np.abs(np.diff(x['action'][:,:7],axis=0)).max()*20<=.901
  assert np.abs(np.diff(x['action'][:,:7],n=2,axis=0)).max()*400<=2.51
  carry=np.flatnonzero(s['labels']=='lift')[0]
  assert ((x['contact'][carry:]==3).sum(1)>=6).all()
  assert x['clearance'][-6:].min()>=.017 and np.all(s['labels'][-6:]=='hold')
  assert x['tilt_deg'][-6:].max()<=8 and x['wrist_deg'][-6:].max()<=5
  assert abs(x['post'][-6:,:7]-s['goal']).max()<=np.deg2rad(.5)
  pixels=((mask>0)&(depth>0)).sum(axis=(2,3))
  if np.any(x['delta'][np.isin(s['labels'],['extract','clear','handoff','hold'])]<.009):
   result.update(reason='lift9mm',phase='qa')
   continue
  if not (pixels[0,0]>=32 and pixels[:,1].max()>0 and pixels[-6:].min()>0):
   result.update(reason='invalid_depth_or_mask',phase='qa')
   continue
  result.update(ok=True,sha=doc['sha'],clear_mm=x['clearance'][-6:].min().item()*1000,
                tilt6=x['tilt_deg'][-6:].max().item(),wrist6=x['wrist_deg'][-6:].max().item())
 return ok
