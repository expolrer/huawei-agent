"""Offline contracts only. Synthetic clocks, sensors and scorer records are never used for results."""
import sys,tempfile,time,json,collections,types
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation as R
from protocol import BASE,ROOT,PICK,check,read,save,sha,plan
import supervise as sup
from build_eval import build
def eval_contract():
 des=plan()
 assert not set(t['sku'] for t in des['fit']+des['val'])&set(des['holdout'])
 assert not set(t['id'] for t in des['fit'])&set(t['id'] for t in des['val'])
 assert sum(des['counts'].values())==523 and len(des['eval'])==67
 with tempfile.TemporaryDirectory(dir=BASE) as temp:
  path=Path(temp)
  sup.EVAL=path
  assert sup.aggregate(des,{})==0
  for i,g in enumerate(des['eval']):
   batch=sup.padded(g);assert len(batch)==8
   rows=[dict(t,ok=False,grasped=False,extracted=False,reason='MOCK') for t in batch if not t.get('padding')]
   save(path/f'batch{i:03}.json',dict(rows=rows,name=g['name'],contract={}))
  assert sup.aggregate(des,{})==523
  rates=read(path/'rates.json');assert rates['complete']
  assert set(map(int,rates['groups']['new_unseen']['per_sku']))==set(des['holdout'])
  assert rates['groups']['new_unseen']['n']==36
def dry():
 # Run the unmodified 210-step scoring/feedback loop against a deterministic CPU stub.
 from types import SimpleNamespace as NS
 N=8;ii=np.arange(N);wb=BASE;idx=0;batch={'tag':'mock','sha':'mock','weights':'mock'}
 items=[dict(q=[1.,0.,0.,0.],level=0) for _ in range(108)]
 ref={'links':['mock']};lsense=[0]
 poses=np.zeros((N,108,7));poses[:,:,6]=1;poses[:,:,0]=.5;poses[:,:,2]=.18
 start=torch.tensor(poses);q=torch.zeros(N,17);cart=torch.zeros(N,7)
 READY_Q16=np.zeros(16);names=range(17);ix=range(16);lift=16;ai=range(N)
 mapper=NS(arm=list(range(7)),fingers=[[7,8]],from_dofs=lambda v:v)
 def advance(x,i):q.copy_(x)
 arm=NS(get_dof_positions=lambda:q,get_link_transforms=lambda:torch.zeros(N,1,7),get_root_transforms=lambda:cart,set_dof_position_targets=advance)
 ids=torch.arange(2*N)//2+1;se=np.repeat(np.arange(N),2)
 sn=['left_gripper_link1','left_gripper_link2']*N;sids=sn
 def contact(dt):return (torch.ones(N*512,1),None,None,None,torch.ones(N*2,dtype=torch.int32),torch.arange(2*N),torch.nn.functional.pad(ids,(0,N*512-N*2)))
 cv=NS(get_raw_contact_data=contact);sim=NS(step=lambda steps:None,get_physics_simulation_view=lambda:NS(update_articulations_kinematic=lambda:None))
 paths=[str(n+1) for n in ii];PT=NS(sdfPathToInt=lambda s:int(s.split('/')[0]),intToSdfPath=str)
 cam_mats=np.zeros((2,N,4,4));offsets=np.zeros((N,3))
 image=np.ones((N,4,8,8),np.uint16)
 count=[]
 def mock_policy(eye,state):
  assert state.shape==(8,8) and eye is image
  count.append(1)
  return np.zeros((8,16,8))
 def stock():
  a=start.clone();a[ii,ii*3,0]=.29;a[ii,ii*3,2]=.22
  if not count:return start
  return a
 with tempfile.TemporaryDirectory(dir=BASE) as temp:
  run=here=Path(temp);source=BASE/'closed_loop.py'
  space=dict(globals(),**locals())
  space.update(arr=lambda t:t.numpy().copy(),observe=lambda ks,first:image,setstock=lambda poses:start.copy_(poses),
   hand_up=lambda:np.tile([0,0,1],(N,1)),target=lambda q,lv:np.zeros(17),cuda=lambda a:torch.as_tensor(a,dtype=torch.float32),
   shape=lambda k:(np.zeros((8,3)),None),invgoal=lambda x,q:np.zeros(7),config=lambda ks:(np.zeros(N),np.zeros(N)),
   setarm=lambda y,l:(cart,q.clone()),tilt=lambda a:np.zeros(a.shape[:-1]),policy88=mock_policy,dump=save,
   posecheck=lambda *args:[dict(base_mm=0,lift_mm=0,mount_mm=0,link_mm=0,angle_deg=0,q_rad=0) for _ in ii])
  s=build()
  exec(s[s.index('def collect('):s.index("wb=home/")].replace("device='cuda'","device='cpu'"),space)
  jobs=[dict(sku=k,scale=1,seed=k,id=k) for k in range(N)]
  rows=space['collect'](jobs,run)
  assert len(count)==35 and all(r['ok'] and r['extracted'] and r['grasped'] for r in rows)
  q.zero_();count.clear();image[0,1]=0
  rows=space['collect'](jobs,run)
  assert not rows[0]['ok'] and rows[0]['reason']=='empty_head' and sum(r['ok'] for r in rows)==7
  q.zero_();count.clear();image[:,1]=0
  rows=space['collect'](jobs,run)
  assert all(not r['ok'] and r['frames']==0 for r in rows)
if __name__=='__main__':
 eval_contract();dry();print('OFFLINE_CONTRACT_OK')
