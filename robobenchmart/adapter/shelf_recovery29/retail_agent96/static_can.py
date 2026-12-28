"""Estimate a resting horizontal can from registered depth against a calibrated upright reference."""
import numpy as np
from can_axis_sequence import (fixed_view_pairs,points_and_pixels,DepthView,estimate,
                               AmbiguousFit,verify_far_end,Rejected)

def locate(before,views,search,model,profile):
    # Depth is truncated to mm; fit at the bin center, verify with untouched images.
    ref,current,_=fixed_view_pairs(before,views)
    current={k:(z+.0005,r,i,m) for k,(z,r,i,m) in current.items()}
    points,_,_=points_and_pixels(current,search,previous=ref)
    depth=[DepthView.measured(z,k,np.linalg.inv(cam)) for z,_,k,cam in current.values()]
    try:
        _,_,fit=estimate(points,model,[v[3][:3,3] for v in current.values()],views=depth)
        candidates=[fit]
    except AmbiguousFit as exc:candidates=exc.hypotheses
    from scipy.optimize import least_squares
    accepted=[]
    for raw in candidates:
        row=dict(raw)
        h=model.z[-1]
        def axis(a):return np.array([np.cos(a),np.sin(a),0.])
        def res(x):
            d=points-x[:3]
            u=axis(x[3])
            t=d@u
            r=np.linalg.norm(d-t[:,None]*u,axis=1)
            a=np.stack([profile.z,profile.radius],1)
            edge=np.diff(a,axis=0)
            vec=np.stack([t,r],1)[:,None,:]-a[None,:-1,:]
            f=np.clip((vec*edge).sum(2)/np.maximum((edge*edge).sum(1),1e-16),0,1)
            return np.linalg.norm(vec-f[:,:,None]*edge,axis=2).min(1)
        ans=least_squares(res,[*row["origin_m"],np.arctan2(*row["upright"][:2][::-1])],loss='soft_l1',f_scale=.0008)
        row.update(origin_m=ans.x[:3].tolist(),upright=axis(ans.x[3]).tolist())
        row.update(error_m=float(np.mean(abs(ans.fun))),coverage=float(np.mean(abs(ans.fun)<.002)))
        if not ans.success or row['coverage']<.90 or row['error_m']>.001:continue
        try:checks=verify_far_end(views,row,profile)
        except Rejected:continue
        accepted.append((row,checks))
    if not accepted:raise Rejected('no verified can end')
    row,checks=min(accepted,key=lambda pair:pair[0]['error_m'])
    if any(np.linalg.norm(np.subtract(r['origin_m'],row['origin_m']))>.003 or np.dot(r['upright'],row['upright'])<.998 for r,_ in accepted):
        raise Rejected('ambiguous static can orientation')
    return dict(fit=row,end_depth=checks,candidate_count=len(candidates))
