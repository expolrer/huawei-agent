"""Blind two-camera trunk tracking for a fixed slot. No simulator IDs or action interface."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Support:
    xyz: np.ndarray
    pixel: np.ndarray


def world_slot(donor_slot, donor_xz, query_xz):
    t = np.asarray(donor_slot, float).copy()
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-4)
            or np.linalg.det(t[:3,:3]) < .999):
        raise ValueError("Invalid independent shelf calibration")
    dx, dz = np.asarray(query_xz) - np.asarray(donor_xz)
    t[:3,3] += t[:3,:3] @ [dx, 0., dz]
    return t


def rays(shape, intr):
    y, x = np.indices(shape, dtype=np.float32)
    return np.stack(((x-intr[0,2])/intr[0,0], -(y-intr[1,2])/intr[1,1], -np.ones_like(x)), axis=-1)


def point_support(depth, ray, pose, slot, limits):
    # Project the search volume first; do not multiply every full-frame point.
    t = np.linalg.solve(slot, pose)
    lo, hi = limits
    corners = np.array([[x,y,z] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]])
    cam = (corners-t[:3,3]) @ t[:3,:3]
    h,w = depth.shape
    if np.all(cam[:,2] >= 0):
        return Support(np.empty((0,3)), np.empty(0,int))
    if np.all(cam[:,2] < -.005):
        xy = cam[:,:2] / -cam[:,2,None]
        ix=(xy[:,0]-ray[0,0,0])/(ray[0,1,0]-ray[0,0,0])
        iy=(xy[:,1]-ray[0,0,1])/(ray[1,0,1]-ray[0,0,1])
        x0,x1 = np.clip([int(np.floor(ix.min()))-1,int(np.ceil(ix.max()))+2],0,w)
        y0,y1 = np.clip([int(np.floor(iy.min()))-1,int(np.ceil(iy.max()))+2],0,h)
    else:
        x0,x1,y0,y1 = 0,w,0,h
    patch = depth[y0:y1,x0:x1]
    y,x = np.nonzero((patch>0)&(patch<4000))
    y,x = y+y0,x+x0
    pts = (ray[y,x] * (depth[y,x,None]*.001)) @ t[:3,:3].T + t[:3,3]
    ok = ((pts>=lo)&(pts<=hi)).all(axis=1)
    return Support(pts[ok], (y*w+x)[ok])


def proposals(pts):
    if len(pts)<10:
        return []
    # One vote per occupied 3 mm voxel prevents a near wrist from dominating.
    _,i = np.unique(np.floor(pts/.003).astype(int), axis=0, return_index=True)
    p = pts[i]
    rng = np.random.default_rng(2406)
    a,b,c = p[rng.integers(len(p), size=(3,384)),:2]
    u,v = b-a,c-a
    det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    good = np.abs(det)>.00007
    a,u,v,det = a[good],u[good],v[good],det[good]
    uu,vv=(u*u).sum(axis=1)*.5,(v*v).sum(axis=1)*.5
    off=np.column_stack((uu*v[:,1]-vv*u[:,1],u[:,0]*vv-v[:,0]*uu))/det[:,None]
    hypotheses=np.column_stack((a+off,np.linalg.norm(off,axis=1)))
    hypotheses=hypotheses[(hypotheses[:,2]>=.023)&(hypotheses[:,2]<=.052)]
    if not len(hypotheses):
        return []
    _,ix=np.unique(np.rint(hypotheses/.002).astype(int),axis=0,return_index=True)
    results=[]
    for x,y,r in hypotheses[ix]:
        delta=p[:,:2]-[x,y]
        use=np.abs(np.linalg.norm(delta,axis=1)-r)<.003
        v=p[use]
        if len(v)<10 or np.ptp(v[:,2])<.028 or np.ptp(v[:,0])<r*.80:
            continue
        # Front-facing arc, including points on both sides of its centre.
        front=v[v[:,1]<y]
        if len(front)<8 or min(x-front[:,0].min(),front[:,0].max()-x)<.006:
            continue
        results.append((len(v),np.array([x,y,r])))
    return results


class FrontLock:
    def __init__(self):
        self.centre=None
        self.previous=None
        self.misses=0
        self.lost=False

    def update(self, depths, ray, poses, slot):
        empty=[np.empty(0,int) for _ in depths]
        if self.lost:
            return "lost",None,empty
        if self.centre is None:
            limits=(np.array([-.051,-.012,.024]),np.array([.051,.38,.106]))
        else:
            x,y,r=self.centre
            limits=(np.array([x-r-.022,y-r-.025,.024]),np.array([x+r+.022,y+r+.025,.140]))
        supp=[point_support(d,k,t,slot,limits) for d,k,t in zip(depths,ray,poses)]
        choices=proposals(np.concatenate([s.xyz for s in supp]))
        if self.centre is None:
            choices=[(n,h) for n,h in choices if abs(h[0])<.026 and h[1]>0]
            if choices:
                # A less visible front object must not lose merely on vote count.
                y0=min(h[1] for _,h in choices)
                choices=[(n,h) for n,h in choices if h[1]<y0+.015]
        else:
            choices=[(n,h) for n,h in choices if np.linalg.norm(h[:2]-self.centre[:2])<=.018
                     and abs(h[2]-self.centre[2])<.009]
        if not choices:
            self.misses+=1
            if self.centre is not None and self.misses>=3:
                self.lost=True
            return ("lost" if self.lost else "no_observation"),None,empty
        _,best=max(choices,key=lambda ch:ch[0])
        self.centre=best
        self.misses=0
        pix=[s.pixel[np.abs(np.linalg.norm(s.xyz[:,:2]-best[:2],axis=1)-best[2])<.003] for s in supp]
        return "observed",best.tolist(),pix
