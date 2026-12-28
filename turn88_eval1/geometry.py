# Training and evaluation diagnostics. No privileged geometry enters Actor or Value.
def visibility(ks,live,pose,worldcams):
 import itertools
 bounds=np.array([items[3*k]['bounds'] for k in ks])
 corners=bounds[:,None,0]+(bounds[:,None,1]-bounds[:,None,0])*np.array(list(itertools.product([0,1],repeat=3)))[None]
 world=corners@R.from_quat(pose[:,3:]).as_matrix().transpose(0,2,1)+(pose[:,:3]+offsets)[:,None]
 cam=worldcams.reshape(2,N,4,4)
 local=(world[None]-cam[:,:,:3,3][:,:,None])@cam[:,:,:3,:3]
 depth=-local[:,:,:,2:]
 F1=np.array([25.68,wrist_focal])[:,None,None,None]*96/36
 px=local[:,:,:,:2]*F1/depth.clip(.008)+np.array([48,36])[None,None,None]
 out=np.zeros((N,2,6),np.float32)
 for e in range(N):
  for j in range(2):
   m=live[e,2*j+1].astype(bool)
   area=m.sum()
   if area<6:continue
   crop=bool(m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any())
   p=px[j,e];a=p.min(0);b=p.max(0)
   size=np.maximum(.1,b-a)
   inside=np.prod(np.maximum(0,np.minimum([96,72],b)-np.maximum([0,0],a))/size)
   if np.min(depth[j,e])<=.008:inside=0.
   # proxy for occlusion: silhouette vs projected bounding rectangle clipped to the frame
   ratio=min(1.,area/max(10.,np.prod(np.minimum([96,72],size))*max(.12,inside)*.68))
   full=inside>.99 and not crop
   quality=(.12+.46*inside+.29*ratio+.13*full)*min(1.,area/36)
   out[e,j]=[quality,1,full,crop,inside,ratio]
 return out
