from launch import *
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
sys.path[:0]=[str(X.parents[2]),str(X.parents[1])]
from path96 import fk,BASE_X,DY
direc=X/sys.argv[1]/'trial_000'
raw=read(direc/'results.json')['rows']
data=np.load(direc/'motion.npz')
fields={k:data[k] for k in 'post action pixel_counts object_pose tilt_deg release_age receiver force mode clearance'.split()}
print(Counter((r['cohort'],r['outcome']) for r in raw))
for r in raw:
 k=r['env'];n=r['frames']
 if r['ok'] and k not in list(map(int,sys.argv[2:])):continue
 fs={key:a[:n,k] for key,a in fields.items()};t0=r.get('first_grip')
 print(k,r['reason'],r['phase'],r['short_mm'],r['events'][:1])
 for t in ([t0] if t0 else [])+list(range(max(0,n-15),n,3))+[n-1]:
  T=fk(fs['post'][t,:7])
  p=fs['object_pose'][t]
  R=Rotation.from_quat(p[3:]).as_matrix()
  delta=(p[:3]-fs['receiver'][t])*1000
  print(t,int(fs['mode'][t]),int(fs['release_age'][t]),'incl',np.round(R[:2,2]*57.3,1),'TCP',np.round(T[:3,3]*1e3,1),'err',delta.round(1),'force',np.round(fs['force'][t].mean(0),1),'w',round(fs['post'][t,7]*1000,1))
