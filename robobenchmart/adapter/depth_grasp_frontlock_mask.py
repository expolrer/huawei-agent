"""Visible raw-depth silhouette baseline. Zero-depth pixels never become measured support."""
import cv2
import numpy as np

from depth_grasp_frontlock import point_support


def visible_mask(depth,ray,pose,slot,hyp,seed_pixels,diameter,height):
    out=np.zeros(depth.shape,np.uint8)
    if hyp is None or len(seed_pixels)<8:
        return out
    x,y,r=np.asarray(hyp,float)
    if not np.isfinite([x,y,r,diameter,height]).all() or not (.023<=r<=.052 and .035<=diameter<=.14 and .07<=height<=.40):
        raise ValueError("Invalid registered upright container geometry")
    # Metric clipping is done before image connectivity; never fill a hole across bottles.
    radius=diameter*.5+.005
    limits=(np.array([x-radius,y-radius,.003]),np.array([x+radius,y+radius,height+.025]))
    candidates=point_support(depth,ray,pose,slot,limits)
    d=np.linalg.norm(candidates.xyz[:,:2]-[x,y],axis=1)
    out.ravel()[candidates.pixel[d<=radius]]=1
    _,labels=cv2.connectedComponents(out,connectivity=8)
    ids,counts=np.unique(labels.ravel()[seed_pixels],return_counts=True)
    valid=ids[(ids>0)&(counts>=8)]
    return np.isin(labels,valid).astype(np.uint8)


def overlap_metrics(pred,truth):
    if pred.shape!=truth.shape or pred.ndim!=3 or not np.isin(pred,[0,1]).all() or not np.isin(truth,[0,1]).all():
        raise ValueError("Need binary masks aligned by observation and original pixels")
    p,g=pred.astype(bool),truth.astype(bool)
    n=p.sum(axis=(1,2))
    t=g.sum(axis=(1,2))
    inter=(p&g).sum(axis=(1,2))
    return [dict(predicted=int(b),visible=int(c),intersection=int(a),
                 iou=float(a/(b+c-a)) if b+c-a else None)
            for a,b,c in zip(inter,n,t)]
