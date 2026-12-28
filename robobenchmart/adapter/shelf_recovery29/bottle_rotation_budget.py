"""Read-only analytic envelope of a lateral quarter-turn. No simulator actions."""
import numpy as np


def quarter_span(vertices):
    """Worst projected diameter over all axial rolls and all tilt angles in [0, pi/2]."""
    from scipy.spatial import ConvexHull
    v=np.asarray(vertices,float)
    if v.ndim!=2 or v.shape[1]!=3 or len(v)<4 or not np.isfinite(v).all():
        raise ValueError("invalid product vertices")
    # For each vertex pair the roll can align the horizontal difference with X.
    # Then the tilt extremum is hypot(horizontal distance, axial distance).
    v=v[ConvexHull(v).vertices]
    best=0.
    for i in range(0,len(v),128):
        delta=v[i:i+128,None,:]-v[None,:,:]
        best=max(best,float(np.einsum("ijk,ijk->ij",delta,delta).max()))
    return np.sqrt(best)


def pivot_reach(vertices,height):
    """Worst reach on the base and cap sides if the grasp point stays fixed."""
    v=np.asarray(vertices,float)
    if not np.isfinite(height) or not v[:,2].min()<height<v[:,2].max():
        raise ValueError("grasp outside package")
    radial=np.linalg.norm(v[:,:2],axis=1)
    z=v[:,2]-height
    return tuple(float(np.hypot(radial,np.maximum(sign*z,0)).max()) for sign in (-1,1))


def observed_envelope(vertices,origin,axis,cell):
    """Bound every axial spin at one observed pose, without using simulator transforms."""
    v=np.asarray(vertices,float)
    origin=np.asarray(origin,float)
    axis=np.asarray(axis,float)
    if (origin.shape!=(3,) or axis.shape!=(3,) or v.ndim!=2 or v.shape[1]!=3 or len(v)<4
            or not np.isfinite(v).all() or not np.isfinite(origin).all()
            or not abs(np.linalg.norm(axis)-1)<1e-5):
        raise ValueError("invalid visual axis or vertices")
    axis=axis/np.linalg.norm(axis)
    center=origin+np.outer(v[:,2],axis)
    radius=np.outer(np.linalg.norm(v[:,:2],axis=1),np.sqrt(np.maximum(0,1-axis**2)))
    low=(center-radius).min(axis=0)
    high=(center+radius).max(axis=0)
    front=cell.front-high[1]
    return dict(front_mm=1000*front,clear_front=bool(front>=cell.margin),
                dx_min_mm=1000*(cell.x_min+cell.margin-low[0]),
                dx_max_mm=1000*(cell.x_max-cell.margin-high[0]),
                lateral_mm=1000*min(low[0]-cell.x_min,cell.x_max-high[0]),
                floor_mm=1000*(low[2]-cell.floor),motion_authorized=False)


def shift_review(rows):
    """Intersect all-spin lateral bounds at observed stations, not between them."""
    inside=[r for r in rows if not r["clear_front"]]
    if not inside:
        return dict(status="clear_front",motion_authorized=False)
    bounds=np.asarray([(r["dx_min_mm"],r["dx_max_mm"]) for r in inside],float)
    if not np.isfinite(bounds).all():
        raise ValueError("invalid lateral bound")
    lo,hi=float(bounds[:,0].max()),float(bounds[:,1].min())
    status=("fixed_offset" if lo<=hi else
            "varying_offset" if np.all(bounds[:,0]<=bounds[:,1]) else "insufficient_width")
    return dict(status=status,stations=len(inside),low_mm=lo,high_mm=hi,
                nearest_mm=float(np.clip(0,lo,hi)) if lo<=hi else None,motion_authorized=False)


def spin_limits(vertices,available):
    """Continuous side tilt from upright with arbitrary spin and a movable center."""
    from scipy.spatial import ConvexHull
    v=np.asarray(vertices,float)
    if not np.isfinite(available) or available<=0:
        raise ValueError("invalid clear lane width")
    v=v[ConvexHull(v).vertices]
    z=v[:,2]
    radius=np.linalg.norm(v[:,:2],axis=1)
    width=0.
    limit=np.pi/2
    # For each pair solve dz*sin(theta)+(r1+r2)*cos(theta) = available
    # on the rising branch. Left and right extremes may come from different rolls.
    for i in range(0,len(v),128):
        dz=np.abs(z[i:i+128,None]-z)
        rr=radius[i:i+128,None]+radius
        length=np.hypot(dz,rr)
        width=max(width,float(length.max()))
        blocked=length>available
        if blocked.any():
            first=np.arctan2(dz[blocked],rr[blocked])-np.arccos(available/length[blocked])
            limit=min(limit,max(0.,float(first.min())))
    return dict(width_m=width,upright_fits=bool(2*radius.max()<=available),
                max_tilt_deg=float(np.degrees(limit)),motion_authorized=False)


def tilt_shift_review(rows,up):
    """Find dx=k*(up-up0) intervals for a monotone side-to-up visual trace."""
    up=np.asarray(up,float)
    if (not rows or up.shape!=(len(rows),) or not np.isfinite(up).all()
            or np.max(np.abs(up))>1.00001 or (np.diff(up)<-1e-5).any()):
        raise ValueError("invalid tilt series")
    before=[(r,u-up[0]) for r,u in zip(rows,up) if not r["clear_front"]]
    if not before or len(before)!=next((i for i,r in enumerate(rows) if r["clear_front"]),len(rows)):
        raise ValueError("expected single shelf exit")
    lo,hi=-np.inf,np.inf
    for r,d in before:
        a,b=r["dx_min_mm"],r["dx_max_mm"]
        if not np.isfinite([a,b]).all():
            raise ValueError("invalid span")
        if d<=1e-6:
            if not a<=0<=b:
                return dict(status="anchor_outside",motion_authorized=False)
            continue
        lo,hi=max(lo,a/d),min(hi,b/d)
    if not np.isfinite([lo,hi]).all() or lo>hi:
        return dict(status="no_fit",motion_authorized=False)
    k=(lo+hi)/2
    return dict(status="sample_fit",low_mm=lo,high_mm=hi,k_mm=k,
                offsets_mm=[k*d for r,d in before],motion_authorized=False)


def clipped_product_x(vertices,edges,pose,front):
    """Exact lateral span of a convex hull on the shelf side of the front plane."""
    p=vertices@pose[:3,:3].T+pose[:3,3]
    inside=p[:,1]>=front
    if not inside.any():
        return None
    xs=p[inside,0]
    if not inside.all():
        a,b=edges.T
        crossing=inside[a]!=inside[b]
        left=p[a[crossing]]
        right=p[b[crossing]]
        t=(front-left[:,1])/(right[:,1]-left[:,1])
        xs=np.r_[xs,left[:,0]+t*(right[:,0]-left[:,0])]
    return float(xs.min()),float(xs.max())


def audit_lanes(parts,ticks,cell):
    """Posthoc collision-hull review; not an input to pose fitting or control."""
    from scipy.spatial import ConvexHull
    hulls=[]
    for part in parts:
        xyz=np.asarray(part,float)
        if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():
            raise ValueError("invalid collision hull")
        faces=ConvexHull(xyz).simplices
        edges=np.vstack([faces[:,[i,(i+1)%3]] for i in range(3)])
        hulls.append((xyz,np.unique(np.sort(edges,axis=1),axis=0)))
    if not hulls:
        raise ValueError("empty collision geometry")
    metrics=dict(samples=0,outside_ticks=0,arm_contacts=0,neighbor_contacts=0,
                 new_product_contacts=0,neighbor_disturbed=0,fully_outside_shelf_ticks=0)
    worst=None
    for i,row in enumerate(ticks):
        pose=np.asarray(row["actor_pose_slot"],float)
        if (row["tick"]!=i or pose.shape!=(4,4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3],[0,0,0,1],rtol=0,atol=1e-6)
                or not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),rtol=0,atol=1e-5)
                or np.linalg.det(pose[:3,:3])<0):
            raise ValueError("missing tick or invalid pose")
        metrics["samples"]+=1
        for key,field in (("arm_contacts","non_target_arm_contacts"),("neighbor_contacts","target_neighbor_contact"),
                          ("new_product_contacts","new_product_contacts"),("neighbor_disturbed","neighbor_disturbed")):
            metrics[key]+=int(bool(row[field]))
        spans=[s for v,e in hulls if (s:=clipped_product_x(v,e,pose,cell.front)) is not None]
        if not spans:
            metrics["fully_outside_shelf_ticks"]+=1
            continue
        margin,side=min((min(s[0] for s in spans)-cell.x_min,"left"),
                        (cell.x_max-max(s[1] for s in spans),"right"))
        if i==0:
            metrics["initial_margin_mm"]=margin*1000
        if margin<0:
            metrics["outside_ticks"]+=1
            metrics.setdefault("first_outside",i)
            metrics["last_outside"]=i
        if worst is None or margin*1000<worst["margin_mm"]:
            worst=dict(tick=i,phase=row["phase"],side=side,margin_mm=margin*1000)
    if worst is None:
        raise ValueError("no observed shelf occupancy")
    metrics["added_overhang_mm"]=max(0.,min(0.,metrics.get("initial_margin_mm",0.))-worst["margin_mm"])
    return dict(metrics,worst=worst)


def rotation_budget(vertices,cell,center,grasp_z=None):
    v=np.asarray(vertices,float)
    diameter=quarter_span(v)
    h=float(np.ptp(v[:,2]))
    x,y=map(float,center)
    if not (cell.x_min<x<cell.x_max and cell.front<y<cell.back):
        raise ValueError("front item not in its own lane")
    available=cell.x_max-cell.x_min-2*cell.margin
    vertical=cell.ceiling-cell.floor-2*cell.margin if cell.ceiling is not None else np.inf
    # Rotation about the shelf depth axis preserves Y. This is the displacement
    # needed to clear the deck front completely, not a validated withdrawal path.
    exit_m=y-cell.front+float(np.linalg.norm(v[:,:2],axis=1).max())+cell.margin
    result=dict(height_mm=h*1000,usable_width_mm=available*1000,
                worst_span_mm=float(diameter*1000),width_reserve_mm=float((available-diameter)*1000),
                full_front_clearance_travel_mm=exit_m*1000,motion_authorized=False)
    if available<h:
        result["constraint"]="horizontal_exceeds_lane"
    elif min(available,vertical)<diameter:
        result["constraint"]="angle_or_roll_dependent"
    else:
        result["constraint"]="translation_envelope_fits"
    if grasp_z is not None:
        base,cap=pivot_reach(v,grasp_z)
        result["fixed_pivot_reserve_mm"]=1000*(min(available,vertical)-base-cap)
        result["fixed_center_both_directions_mm"]=1000*(min(x-cell.x_min,cell.x_max-x)-cell.margin-max(base,cap))
    return result
