"""Offline projection bounds for a tipped product beside upright stock."""
import numpy as np


def projected_support(vertices, axis, directions):
    """GLB hull support maximized over all spins around its longitudinal axis."""
    from scipy.spatial import ConvexHull
    v=np.asarray(vertices,float)
    a=np.asarray(axis,float)
    n=np.asarray(directions,float)
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or len(v)<4
            or a.shape!=(3,) or not abs(np.linalg.norm(a)-1)<1e-5
            or n.ndim!=2 or n.shape[1]!=3 or not len(n)
            or not np.allclose(np.linalg.norm(n,axis=1),1,atol=1e-8,rtol=0)):
        raise ValueError("invalid support geometry")
    v=v[ConvexHull(v).vertices]
    z=v[:,2]-v[:,2].min()
    r=np.linalg.norm(v[:,:2],axis=1)
    u=n@(a/np.linalg.norm(a))
    side=np.sqrt(np.maximum(0,1-u*u))
    return np.concatenate([(np.outer(u[i:i+128],z)+np.outer(side[i:i+128],r)).max(axis=1)
                           for i in range(0,len(u),128)])


def sweep_review(vertices,origin,axis,obstacles,offsets_mm):
    """Each obstacle must have one separating plane for the entire trial segment."""
    angle=np.arange(1440)*np.pi/720
    n=np.column_stack((np.cos(angle),np.sin(angle),np.zeros_like(angle)))
    origin=np.asarray(origin,float)
    offsets=np.asarray(offsets_mm,float)
    if (origin.shape!=(3,) or not np.isfinite(origin).all() or offsets.ndim!=2
            or offsets.shape[1]!=2 or not len(offsets) or not np.isfinite(offsets).all()
            or not obstacles):
        raise ValueError("invalid review geometry")
    target=n@origin+projected_support(vertices,axis,n)
    shifts=offsets@n[:,:2].T
    rows=[]
    for key,(center,mesh) in obstacles.items():
        center=np.asarray(center,float)
        if center.shape!=(3,) or not np.isfinite(center).all():
            raise ValueError("invalid neighbor")
        gap=1000*(n@center-projected_support(mesh,[0,0,1],-n)-target)
        rows.append(dict(slot=key,start_mm=float(gap.max()),
                         end_mm=(gap-shifts).max(axis=1).tolist(),
                         sweep_mm=(gap-np.maximum(0,shifts)).max(axis=1).tolist()))
    return dict(motion_authorized=False,offsets_mm=offsets.tolist(),neighbors=rows)


def review_archive(root, assets, shelf, name):
    """Compare trial offsets, using recorded layout for the occluded rows only as a prior."""
    import json
    import trimesh
    from review_fallen_neighbors import locate, verified_layout
    from full_shelf_visual_probe import package_asset
    from full_shelf_recovery_probe import checked
    from verified_shelf_variant import SHA

    t,=[t for t in json.loads((root/"full_shelf_visual_readback.json").read_bytes())["trials"]
        if t["case"]==name]
    slot,slots=verified_layout(shelf,np.array(t["nominal_box_shelf_m"]))
    if tuple(t["slot"])!=slot:
        raise ValueError("station does not match slot")
    result=locate(root,t,assets,slots=slots,diagnostic_profile=True)
    if not result.get("profile") or result["warning"] not in ("no_lateral_warning","gap_unresolved"):
        raise ValueError("unresolved neighbor")
    records=json.loads(checked(shelf/"manifest.json",SHA["manifest.json"]))["placement_records"]
    gap=json.loads((root/"row_gap3.json").read_bytes())["rows"]
    def mesh(n):
        return trimesh.load(package_asset(assets,n),force="mesh").vertices
    obs={}
    for r in records:
        l,c,j=[r[k] for k in ("level","column","row")]
        if l!=slot[0] or abs(c-slot[1])>1 or (c==slot[1] and j==1):
            continue
        suffix="."+r["sku"]+":0:%d:%d:%d"%(l-1,c-1,j-1)
        delta,=[v["shift_mm"] for k,v in gap.items() if k.endswith(suffix)]
        center=np.mean([r["collision_min_m"],r["collision_max_m"]],axis=0)+np.array(delta)/1000
        if r["sku"]==result["adjacent"] and j==1:
            center[:2]=result["profile"]["center"]
        obs[f"{c}/{j}"]=(center,mesh(r["sku"]))
    if len(obs)!=8:
        raise ValueError("incomplete inside-column layout")
    sign=np.sign(result["axis"][0])
    offsets=[[-sign*dx,-dy] for dx,dy in [(0,0),(4,0),(4,4),(6,6),(8,8)]]
    out=sweep_review(mesh(slots[slot[:2]]),result["origin_m"],result["axis"],obs,offsets)
    return dict(out,case=name,warning=result["warning"],adjacent=result["adjacent"],
                origin_m=result["origin_m"],axis=result["axis"])
