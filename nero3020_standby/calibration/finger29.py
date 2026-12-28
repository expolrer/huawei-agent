from pxr import Usd,UsdGeom as G
from scipy.spatial import ConvexHull
from skill_path96 import *
import json
s=Usd.Stage.Open('work/portable/hybrid/yam108.usda')
cache=G.XformCache()
pads=[]
for j in (1,2):
 b=s.GetPrimAtPath('/World/dual_nero/left_gripper_link'+str(j))
 z=joints['left_gripper_joint'+str(j)].find('origin')
 A=Rot.from_euler('xyz',np.fromstring(z.get('rpy'),sep=' ')).as_matrix()
 o=np.fromstring(z.get('xyz'),sep=' ')-[0.,0.,.112]
 pts=[]
 for x in Usd.PrimRange(b,Usd.TraverseInstanceProxies()):
  if 'collision' not in str(x.GetPath()).lower() or not x.IsA(G.Mesh):continue
  R=np.array(cache.ComputeRelativeTransform(x,b)[0]).T
  a=np.array(G.Mesh(x).GetPointsAttr().Get())@R[:3,:3].T+R[:3,3]
  pts.append(a@A.T+o)
 p=np.vstack(pts)
 p=p[ConvexHull(p).vertices]
 print(j,p.min(0),p.max(0))
 pads.append(p)
np.savez('finger29.npz',*pads)
for r in json.load(open('balance03.json'))['rows'][:36]:
 if r['status']!='ok':continue
 i=r['idx'];name,q,g,d,e=r['steps'][7];T=fk(np.asarray(q))
 assert name=='align'
 low=[min((p+[0,g/2*sd,0])@T[2,:3])+T[2,3]-.18 for p,sd in zip(pads,[1,-1])]
 print(i,round(T[2,3]*1000-180,2),round(g*1000),np.round(np.array(low)*1000,2))