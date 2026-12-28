import sys,json
sys.path.insert(0,'..')
from path96 import *
d=np.load('legacy.npz')
Y=d['Y'].astype(float).copy()
err=[]
for k,y in enumerate(Y):
 if not d['valid'][k]:continue
 old=y.copy()
 y[0,4:7]=[1.50,.07,.20]
 y[1,4:7]=[2.36,.53,.50]
 y[2:14,4]+=np.pi
 y[2:14,5:7]*=-1
 q=y[13,:7]
 errors=[]
 for i in range(14,28):
  T=fk(old[i,:7])
  a=np.interp(i,[13,15,17,19,21,23,25,26,27],[0,-.115,-.29,-.455,-.57,-.34,-.28,-.41,-.51])
  p=T[:3,3].copy()
  if i>=26:
   v=fk(old[25,:7])[:3,3]
   p=v+np.array([-.060 if i==26 else -.112,-.022 if i==26 else -.048,0])
  D=T[:3,:3]@rz(np.pi)@rx(a)
  if i>=21:
   D=orientation(1)@rz(np.pi)@rx(a)
  guess=q.copy()
  guess[2]=np.interp(i,[13,15,17,18,19,20,21,23,27],[y[13,2],.69,1.08,1.23,1.42,1.58,1.71,1.8,1.86])
  q,dist,ang=solve(p,D,guess,.005,70)
  errors.append((1000*dist,ang*57.296))
  y[i,:7]=q
 err.append(np.max(errors,0))
 if k==8:print('sample',y[13:,:7].round(2))
 print(k,'worst',np.round(err[-1],2),'maxstep',round(np.abs(np.diff(y[13:,:7],axis=0)).max(),2),'place up',round(-fk(y[24,:7])[2,0],4))
Y=np.clip(Y,np.r_[lo,0],np.r_[hi,.1])
np.savez('demonstrations.npz',Y=Y.astype(np.float32),valid=d['valid'],seeds=d['seeds'])
print('worst all',np.max(err,axis=0))
