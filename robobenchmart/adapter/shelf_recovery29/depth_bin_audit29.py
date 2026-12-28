"""Offline upright wall diagnostic for truncated millimetre depth; never authorizes motion."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from recovery import Rejected, foreground


def wall_box(near, far, initial, radius, facets):
    """Outer XY enclosure. Unknown polygon yaw lies between the two concentric circles."""
    near, far, initial = (np.asarray(v, float) for v in (near, far, initial))
    if (near.shape != far.shape or near.ndim != 2 or near.shape[1] != 2 or len(near)<65
            or initial.shape != (2,) or not np.isfinite(np.r_[near.ravel(),far.ravel(),initial]).all()
            or not .015 < radius < .075 or not 12 <= facets <= 256):
        raise Rejected("invalid upright wall inputs")
    ray = far-near
    ray2 = np.sum(ray**2,axis=1)
    if np.any(ray2<1.e-12) or np.any(ray2>4.e-6):
        raise Rejected("invalid depth bin")
    # A visible entry cannot start inside the inscribed disk. Its ray segment
    # must intersect the outer disk. These are necessary, not sufficient tests.
    inner = radius*np.cos(np.pi/facets)
    mid = .5*(near+far)
    def residual(x):
        return np.linalg.norm(mid-x,axis=1)-radius*np.sinc(1/facets)
    fit = least_squares(residual, initial, loss="soft_l1", f_scale=.00035).x
    if np.max(abs(fit-initial))>.015 or np.max(abs(residual(fit)))>.0015:
        raise Rejected("inconsistent wall or another instance")
    # Subdivide the full +/-16 mm lane, not a patch around a fitted answer.
    boxes = initial[None,:]
    half = .016
    for _ in range(12):
        half *= .5
        grid = boxes[:,None,:]+half*np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
        grid = grid.reshape(-1,2)
        # The distance to a segment or point is 1-Lipschitz.
        slack = np.sqrt(2)*half+2.e-6
        for a,d,d2 in zip(near,ray,ray2):
            u = grid-a
            t = np.clip((u@d)/d2,0.,1.)
            close = u-t[:,None]*d
            ok = ((np.sum(u*u,axis=1)>=(max(0.,inner-slack))**2)
                  & (np.sum(close*close,axis=1)<=(radius+slack)**2))
            grid = grid[ok]
            if not len(grid):
                raise Rejected("no joint upright depth-bin solution")
        if len(grid)>40000:
            raise Rejected("unresolved visual depth interval")
        boxes = grid
    bounds = np.stack([boxes.min(0)-half,boxes.max(0)+half],axis=1)
    if np.max(abs(bounds-initial[:,None]))>=.016-1.e-9:
        raise Rejected("center intersects search boundary")
    return dict(midpoint_fit_m=fit.tolist(),outer_xy_m=bounds.tolist(),cells=len(boxes))


def measure(views, nominal, radius, facets):
    crop = nominal.copy()
    crop[:,0] += [-.015,.015]
    crop[1,1] = nominal[:,1].mean()+.005
    crop[:,2] = nominal[0,2]+np.array([.019,.104])
    samples, sizes = [], {}
    for name in ("head","right_head","wrist"):
        z,_,k,t = views[name]
        xyz,(i,j) = foreground(z,np.full_like(z,10.),k,t,crop,with_pixels=True)
        depth = z[i,j]
        if len(depth)<20 or np.max(abs(depth*1000-np.rint(depth*1000)))>1.e-5:
            raise Rejected("missing integer depth samples in "+name)
        sizes[name] = len(depth)
        a = xyz[:,:2]
        samples.append((a, a+.001*(a-t[:2,3])/depth[:,None]))
    near,far = (np.vstack(s) for s in zip(*samples))
    return dict(wall_box(near,far,nominal.mean(0)[:2],radius,facets),counts=sizes)


def run(folder, mesh_path):
    import trimesh
    from short_bottle_upright_audit import compare_upright, RadialProfile
    mesh = trimesh.load(mesh_path,force="scene").to_mesh()
    v = np.unique(np.round(mesh.vertices,8),axis=0)
    levels = np.unique(v[:,2])
    low,high = levels[np.argmax(np.diff(levels)):][:2]
    if low>.012 or high<.105:
        raise Rejected("wrong body span")
    rings = [v[v[:,2]==h,:2] for h in (low,high)]
    for ring in rings:
        theta = np.sort(np.arctan2(ring[:,1],ring[:,0]))
        if (len(theta)!=48 or not np.allclose(np.diff(np.r_[theta,theta[0]+2*np.pi]),np.pi/24,atol=1.e-5)
                or np.max(abs(np.linalg.norm(ring,axis=1)-.028))>1.e-7):
            raise Rejected("wrong SKU wall")
    def unpack(d,stage):
        return {k:tuple(d[f"{stage}_{k}_{i}"] for i in range(4)) for k in ("head","wrist","right_head")}
    with np.load(next(folder.rglob("pivot_views.npz"))) as d:
        nominal,lane = d["nominal"],d["search"]
        model = RadialProfile(d["z"],d["radius"])
        before,after = unpack(d,"pre"),unpack(d,"post")
    with np.load(next(folder.rglob("return_views.npz"))) as d:
        final = unpack(d,"post")
    out = dict(catalog_xy_m=nominal.mean(0)[:2].tolist(),motion_authorized=False)
    for key,views in (("before",before),("shifted",after),("returned",final)):
        check = compare_upright(before,views,nominal,model,lane=lane,front_depth_margin=.005)
        if (check["status"]!="upright_geometry_consistent" or check["absolute_tilt_deg_range"][1]>1.
                or sum("post" in v for v in check["views"].values())!=3):
            raise Rejected("need three consistent upright views")
        out[key] = measure(views,nominal,.028,48)
    return out


if __name__=="__main__":
    import sys
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False))
