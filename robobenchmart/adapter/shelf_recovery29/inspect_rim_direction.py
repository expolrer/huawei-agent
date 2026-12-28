"""Offline depth-only orientation audit for a single supported side-lying package."""
import numpy as np
from scipy.optimize import least_squares

from fallen_transfer import changed, axes, vacated_front_evidence
from full_shelf_temporal_track import radial_depth
from recovery import Rejected


def paired_ray_score(depth, minus, plus):
    """Compare the two poses on exactly the same rays, clipping each loss at 3 mm."""
    shared = np.isfinite(minus) & np.isfinite(plus) & np.isfinite(depth) & (depth > .08)
    if shared.sum() < 30:
        raise Rejected("too few shared rays")
    def losses(offset):
        return [np.minimum(abs(d[shared]-depth[shared]-offset)*1000, 3.) for d in (minus, plus)]
    a,b = losses(.0005)
    edges = [float((x-y).sum()) for x,y in (losses(0.), losses(.001))]
    return dict(shared=len(a), margin_mm=float((a-b).sum()), edge_margins_mm=edges,
                mean_error_mm=[float(a.mean()),float(b.mean())])


def rim_compare(before, after, nominal, model):
    heads = {key:after[key] for key in ("head","right_head")}
    cameras = np.stack([after[key][3][:3,3] for key in ("head","right_head","wrist")])
    if not all(np.linalg.norm(a-b) > .02 for a,b in zip(cameras,np.roll(cameras,1,axis=0))):
        raise Rejected("duplicate or invalid camera")
    vacated_front_evidence(before,heads,nominal)
    h, r = model.z[-1], max(model.radius)
    mid = nominal.mean(0)
    mid[2] = nominal[0,2]+.004+r
    box = mid + np.array([[-.61*h,-1.4*r,-r+.005],[.61*h,1.15*r,r+.002]])
    pts = changed(before,heads,box)
    if len(pts) < 65 or np.ptp(pts[:,0]) < .65*h:
        raise Rejected("insufficient sidewall coverage")
    def fit(sign):
        def decode(x):
            axis = np.array([sign,*x[3:]])
            axis /= np.linalg.norm(axis)
            return mid+x[:3]-.5*h*axis,axis
        def residual(x):
            p,a = decode(x)
            w = pts-p
            d = w@a
            return model.residual(np.c_[d,np.linalg.norm(w-d[:,None]*a,axis=1)])
        b = np.array([.020,.010,.003,.15,.06])
        best = min((least_squares(residual,[dx,0,0,0,0],bounds=(-b,b),loss="cauchy",f_scale=.0015)
                    for dx in (-.008,0,.008)),key=lambda q:q.cost)
        if not best.success or not np.isfinite(best.x).all():
            raise Rejected("unresolved package fit")
        p,a = decode(best.x)
        return np.column_stack((*axes(a),a)),p,best.cost
    poses = [fit(s) for s in (-1.,1.)]
    views = {}
    for name in ("head","right_head","wrist"):
        z,_,k,cam = after[name]
        rays = []
        for R,p,_ in poses:
            T = np.eye(4)
            T[:3,:3],T[:3,3] = R,p
            rays.append(radial_depth(model,T,z.shape,k,cam))
        views[name] = paired_ray_score(z,*rays)
    votes = [poses[0][2]-poses[1][2], *(s["margin_mm"] for s in views.values())]
    if not (min(votes)>0 or max(votes)<0):
        raise Rejected("inconsistent sidewall and depth votes")
    rot,origin,_ = poses[int(votes[0]>0)]
    uncertain = [k for k,row in views.items()
                 if any(edge*votes[0] <= 0 for edge in row["edge_margins_mm"])]
    return dict(axis=rot[:,2].tolist(), origin_m=origin.tolist(), views=views,
                status="require_new_view" if uncertain else "consistent_at_sampled_depth_offsets",
                uncertain_views=uncertain, motion_authorized=False)
