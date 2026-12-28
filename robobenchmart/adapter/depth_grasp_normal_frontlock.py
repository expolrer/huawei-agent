"""Offline round-body localization using measured surface normals and catalogue radius."""
import numpy as np
from depth_grasp_frontlock import point_support


def surfels(depth, ray, pose, slot, limits):
    chunk=point_support(depth,ray,pose,slot,limits)
    h,w=depth.shape
    v,u=np.divmod(chunk.pixel,w)
    use=(v>0)&(v<h-1)&(u>0)&(u<w-1)
    v,u,xyz,px=v[use],u[use],chunk.xyz[use],chunk.pixel[use]
    vr=v[:,None]+[0,0,-1,1]
    ur=u[:,None]+[-1,1,0,0]
    ds=depth[vr,ur].astype(float)
    centre=depth[v,u].astype(float)
    valid=((ds>0)&(ds<4000)&(np.abs(ds-centre[:,None])<=16)).all(axis=1)
    p=ray[vr,ur]*ds[:,:,None]*.001
    n=np.cross(p[:,1]-p[:,0],p[:,3]-p[:,2])
    norm=np.linalg.norm(n,axis=1)
    valid&=norm>1e-10
    n=n/np.maximum(norm,1e-10)[:,None]
    # Orient toward the camera. A rear surface of an opaque cylinder cannot
    # be visible from the front, even if its unsigned radius happens to fit.
    n*=np.where(np.sum(n*ray[v,u],axis=1)>0,-1.,1.)[:,None]
    n=n@np.linalg.solve(slot,pose)[:3,:3].T
    nh=np.linalg.norm(n[:,:2],axis=1)
    valid&=nh>=.85
    return xyz[valid],n[valid,:2]/nh[valid,None],px[valid]


class NormalFrontLock:
    def __init__(self, diameter, height):
        if not (.035<=diameter<=.14 and .07<=height<=.40):
            raise ValueError("Uncalibrated upright container")
        self.r=diameter/2
        self.height=height
        self.centre=None
        self.misses=0
        self.lost=False

    def observe(self,depths,rays,poses,slot):
        r=self.r
        empty=[np.empty(0,int),np.empty(0,int)]
        if self.lost:
            return "lost",None,empty
        if self.centre is None:
            lo,hi=[-.06,-.025,.015],[.06,.38,self.height]
        else:
            x,y=self.centre
            lo,hi=[x-r-.025,y-r-.025,.009],[x+r+.025,y+r+.025,self.height+.035]
        views=[surfels(d,k,p,slot,(np.asarray(lo),np.asarray(hi))) for d,k,p in zip(depths,rays,poses)]
        if len(views)!=2:
            raise ValueError("Two aligned cameras required")
        unique=[]
        for xyz,normal,pixel in views:
            _,i=np.unique(np.floor(xyz/.003).astype(int),axis=0,return_index=True)
            unique.append((xyz[i],normal[i]))
        points=np.concatenate([x for x,n in unique])
        normals=np.concatenate([n for x,n in unique])
        votes=points[:,:2]-r*normals
        if self.centre is None:
            use=(abs(votes[:,0])<.032)&(votes[:,1]>0)
        else:
            use=np.linalg.norm(votes-self.centre,axis=1)<.023
        votes=votes[use]
        candidates=[]
        if votes.size:
            bins,counts=np.unique(np.rint(votes/.004).astype(int),axis=0,return_counts=True)
            for k in np.argsort(-counts,kind="stable")[:24]:
                centre=bins[k]*.004
                nearby=np.linalg.norm(votes-centre,axis=1)<.006
                centre=np.median(votes[nearby],axis=0)
                diff=points[:,:2]-centre
                rad=np.linalg.norm(diff,axis=1)
                good=(abs(rad-r)<=.004)&((diff*normals).sum(axis=1)>=.92*rad)
                q=points[good]
                if len(q)<10 or np.ptp(q[:,2])<.022 or np.ptp(normals[good],axis=0).max()<.60:
                    continue
                if self.centre is not None and np.linalg.norm(centre-self.centre)>.018:
                    continue
                counts_by_view=[int(good[:len(unique[0][0])].sum()),int(good[len(unique[0][0]):].sum())]
                candidates.append((sum(min(n,80) for n in counts_by_view)+min(min(counts_by_view),30),centre))
        if not candidates:
            self.misses+=1
            self.lost=self.centre is not None and self.misses>=3
            return ("lost" if self.lost else "no_observation"),None,empty
        if self.centre is None:
            nearest=min(c[1] for _,c in candidates)
            candidates=[x for x in candidates if x[1][1]<nearest+.015]
        _,self.centre=max(candidates,key=lambda v:v[0])
        self.misses=0
        pixels=[]
        for xyz,n,pix in views:
            d=xyz[:,:2]-self.centre
            rad=np.linalg.norm(d,axis=1)
            ok=(abs(rad-r)<=.004)&((d*n).sum(axis=1)>=.92*rad)
            pixels.append(pix[ok])
        return "observed",[*self.centre,r],pixels
