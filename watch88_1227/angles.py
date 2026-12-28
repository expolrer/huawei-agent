"""Precommit five physically separated fall directions. All transforms in shelf coordinates."""
import sys,json
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
base=Path(__file__).resolve().parent
ref=base.parent/'eval4090_1226'
def bearing(q):
 v=R.from_quat(q).apply([0.,0.,1.])
 return float(np.degrees(np.arctan2(-v[0],v[1])))
def dist(a,b):return abs((a-b+180)%360-180)
def initial_seeds():
 items=json.loads((base.parent/'work/portable/yam108/manifest.json').read_bytes())['items']
 sys.path.insert(0,str(ref))
 from broad_side96 import broad_side
 s=(ref/'entry.py').read_text().split('def initial(ks,seeds):')[1].split(' rt,targets=setarm')[0]
 space=dict(items=items,arr=lambda a:a.copy(),start=np.zeros((36,108,7)),N=36,np=np,Rot=R,broad_side=broad_side,
        rz=lambda a:R.from_euler('z',a).as_matrix(),rx=lambda a:R.from_euler('x',a).as_matrix(),
        config=lambda ks:([items[k*3]['xyz'][1] for k in ks],[items[k*3]['level']*.4 for k in ks]))
 exec('def initial(ks,seeds):'+s+' return poses[np.arange(36),np.arange(36)*3]',space)
 b=np.asarray([o['bounds'] for o in items])
 half=(b[:,1]-b[:,0])/2
 mat=R.from_quat(np.roll([o['q'] for o in items],-1,axis=1)).as_matrix()
 xyz=np.asarray([o['xyz'] for o in items])
 mids=xyz+np.einsum('nij,nj->ni',mat,b.mean(1))
 spans=np.einsum('nij,nj->ni',abs(mat),half)
 runs=[]
 for j in range(5):
  seeds=[47413000+100*j+k for k in range(36)]
  poses=space['initial'](list(range(36)),seeds);group=[]
  for k,q in enumerate(poses):
   i=3*k;cls=(j+k)%5;ang=[0,14,-14,180,164][cls]
   if k==33:ang=[0,13,26,185,200][cls]
   if k==34:ang=[0,-13,-26,175,160][cls]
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
   if not legal.any():raise RuntimeError((k,ang,mid.tolist(),gap.max()))
   m=int(np.argmin(np.where(legal,np.linalg.norm(shifts,axis=1),1.)))
   q2=np.r_[centers[m]-rot.apply(b[i].mean(0)),rot.as_quat()]
   assert dist(ang,bearing(q2[3:]))<1e-4
   group.append(dict(sku=k,seed=seeds[k],heading=ang,kind=cls,pose=q2.tolist(),box_gap_mm=round(float(gap[m])*1000,3)))
  runs.append(group)
 return runs
if __name__=='__main__':
 data=initial_seeds()
 print(len(data)*36,min(x['box_gap_mm'] for g in data for x in g))
