from pxr import Usd,UsdGeom as G,UsdPhysics as P
from scipy.spatial import ConvexHull
from skill_path96 import *
s=Usd.Stage.Open('work/portable/hybrid/yam108.usda')
base=s.GetPrimAtPath('/World/dual_nero/left_gripper_base')
cache=G.XformCache()
pts=[]
for x in Usd.PrimRange(base,Usd.TraverseInstanceProxies()):
 if 'collision' not in str(x.GetPath()).lower():continue
 if not x.IsA(G.Mesh):continue
 R=np.array(cache.ComputeRelativeTransform(x,base)[0]).T
 a=np.array(G.Mesh(x).GetPointsAttr().Get())@R[:3,:3].T+R[:3,3]
 print(x.GetName(),a.shape,np.round(a.min(0),3),np.round(a.max(0),3))
 pts.append(a)
p=np.vstack(pts);p=p[ConvexHull(p).vertices]-[0,0,.112]
np.save('palm.npy',p)
for th in (.17,.235,.31,.36,.423,.475):
 R=Rot.from_euler('y',-th).as_matrix()@np.array([[0,1,0],[1,0,0],[0,0,-1.]])
 y=p@R.T
 print(th,np.round(y.min(0),3),np.round(y.max(0),3))
