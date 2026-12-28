"""Registration of two RGB-D streams against an RGB-D catalogue; no live instance or pose oracle."""
from pathlib import Path
import json,cv2,numpy as np
X=Path(__file__).resolve().parent
F=np.array([136.96,96/np.tan(np.deg2rad(75))])
Y,XI=np.mgrid[:144,:192].astype('f')
RAYS=np.stack([np.stack([(XI-95.5)/fl,(71.5-Y)/fl,-np.ones_like(Y)],-1) for fl in F]).astype('f')
def world(z,cam,j=0):return (RAYS[j]*z[:,:,None]*.001)@cam[:3,:3].T+cam[:3,3]
def catalogue():
 # Standalone product reference images at the nominal stations. No evaluation images.
 book={}
 for ic in range(6):
  with np.load(X/'probe01'/f'cat{ic}.npz') as m:
   for e,j in enumerate(m['index']):
    rgb,mm,mat,mask=[m[k][e,0] for k in ['rgb','mm','mat','mask']]
    # Slot centre is from the planogram, independent of all episode offsets.
    centre=m['initial'][e,j,:3]
    book[int(j)]=(rgb,mm,mat,mask,centre)
 return book
class Ref:
 def __init__(self,book,idx):
  rgb,mm,C,mask,bottom=book[idx]
  rf,zr,cam,mr,front=book[(idx//3)*3]
  self.canonical=np.stack([zr,mr,zr,mr]).astype('uint16')
  self.nom=bottom.copy();self.station_change=0.
  self.origin=front.copy()
  s=(mr!=0)&(zr>0)
  observed=world(zr,cam)[s]-front
  self.h=float(np.clip(np.quantile(observed[:,2],.998)+.002,.08,.34))
  self.radius=np.clip(np.maximum(abs(np.quantile(observed[:,:2],.01,axis=0)),abs(np.quantile(observed[:,:2],.99,axis=0)))+.006,[.024,.024],[.069,.070])
  self.radius[0]=max(self.radius[0],self.radius[1]*.78)
  idxs=np.argwhere((mask==1)&(mm>0))
  self.n=len(idxs)
  if not len(idxs):return
  v,u=idxs[::max(1,len(idxs)//300)].T
  self.colors=rgb[v,u].astype('f')
  self.range=mm[v,u].astype('f')
  self.proj=RAYS[0,v,u]*self.range[:,None]
  self.rot=C[:2,:3].astype('f')
 def register(self,rgb,z,small=None):
  if self.n<12:return np.zeros(2),0.,0.
  # Project the RGB template and depth to candidate positions in the shelf plane.
  def score(cand,step=1):
   p=self.proj[None,::step,:]+((cand-np.array([self.change_x*1000,self.station_change*1000],"f"))@self.rot)[:,None,:]
   depth=-p[:,:,2]
   u=(96+F[0]*p[:,:,0]/depth).astype('i').clip(0,191)
   v=(72-F[0]*p[:,:,1]/depth).astype('i').clip(0,143)
   dz=np.abs(z[v,u].astype('f')-depth)
   dr=np.abs(rgb[v,u].astype('f')-self.colors[None,::step]).mean(2)
   col=np.minimum(dr/58.,1)
   cost=.59*col+.41*np.minimum(dz/14.,1)
   return cost.mean(1),((dz<14)&(dr<80)).mean(1),col.mean(1)
  if small is None:
   off=np.mgrid[-24:25:4,-52:53:4].reshape(2,-1).T.astype('f')
   c,ratio,photo=score(off,3);cen=off[c.argmin()]
   off=cen+np.mgrid[-4:4.1:1,-4:4.1:1].reshape(2,-1).T.astype('f')
  else:off=np.array(small,dtype='f')*1000+np.mgrid[-3:3.1:1.5,-3:3.1:1.5].reshape(2,-1).T.astype('f')
  c,ratio,photo=score(off)
  i=c.argmin()
  return off[i].astype(float)/1000,float(ratio[i]),float(1-photo[i])
def segment(refs,rgb,mm,mats,centres):
 n=len(refs);out=np.zeros((n,4,144,192),dtype='uint16')
 out[:,::2]=mm
 for e,ref in enumerate(refs):
  xyz=centres[e];h=ref.h;rx,ry=ref.radius
  for j in range(2):
   cam=mats[e,j].astype('f')
   box=np.array([[x,y,z] for x in (-rx,rx) for y in (-ry,ry) for z in (0,h+.006)],'f')
   pcs=(box+xyz-cam[:3,3])@cam[:3,:3]
   if (-pcs[:,2]).max()<.02:continue
   puv=np.array([[95.5,71.5]])+F[j]*pcs[:,:2]*[1,-1]/(-pcs[:,2:]).clip(.001)
   l,t=np.maximum(0,np.floor(puv.min(0)).astype(int)-1)
   r,b=np.minimum([192,144],np.ceil(puv.max(0)).astype(int)+2)
   if l>=r or t>=b:continue
   z=mm[e,j,t:b,l:r];local=(RAYS[j,t:b,l:r]*z[:,:,None]*.001)@cam[:3,:3].T+(cam[:3,3]-xyz).astype('f')
   inside=(np.abs(local[:,:,0])<rx)&(np.abs(local[:,:,1])<ry)&(local[:,:,2]>.001)&(local[:,:,2]<h+.006)&(z>0)
   # Keep the observed surface around the colour-registered product. Reject foreground occlusions.
   out[e,2*j+1,t:b,l:r]=inside
 return out
if __name__=='__main__':
 book=catalogue();errors=[];bad=[]
 for ic in range(6,12):
  p=X/'probe01'/f'cat{ic}.npz'
  if not p.is_file():break
  with np.load(p) as m:
   rgb,z,mat,mask,initial,indices=[m[k] for k in ('rgb','mm','mat','mask','initial','index')]
  refs=[Ref(book,int(i)) for i in indices];a=[]
  for e,ref in enumerate(refs):
   delta,v,c=ref.register(rgb[e,0],z[e,0]);pos=ref.nom+np.r_[delta,0];a.append(pos)
   err=(pos-initial[e,indices[e],:3])[:2]*1000
   if np.linalg.norm(err)>5 or v<.5:bad.append([int(indices[e]),np.round(err,2).tolist(),round(v,2),round(c,2)])
   errors.append([*err,v,c])
  seg=segment(refs,rgb,z,mat,a)[:,1].astype(bool);m=mask[:,0].astype(bool)
  iou=(seg&m).sum((1,2))/np.maximum(1,(seg|m).sum((1,2)))
  print(ic,'IoU',np.percentile(iou,[0,10,50,90]).round(2))
 if errors:
  print(np.percentile(np.linalg.norm(np.array(errors)[:,:2],axis=1),[0,50,90,95,100]),bad[:12])
