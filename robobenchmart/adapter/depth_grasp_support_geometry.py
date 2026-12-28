"""Controlled bottle-foot geometry correction without changing the visual mesh."""

import numpy as np


def flatten_proxy_foot(vertices):
    xyz=np.asarray(vertices,dtype=float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite bottle vertices")
    lo,hi=xyz.min(0),xyz.max(0)
    centre=(lo[:2]+hi[:2])*.5
    radii=np.linalg.norm(xyz[:,:2]-centre,axis=1)
    foot=np.isclose(xyz[:,2],lo[2],atol=1.e-7,rtol=0.)
    if radii[foot].max()>.1*radii.max():
        raise ValueError("Existing support already has an appreciable footprint")
    near=xyz[:,2]-lo[2]
    ring=(near>1.e-7)&(near<=.003)&(radii>=.75*radii.max())
    if not np.any(ring):
        raise ValueError("No wide support ring within 3 mm of the existing bottom")
    z=float(xyz[ring,2].min())
    first=np.isclose(xyz[:,2],z,atol=1.e-7,rtol=0.)
    corrected=xyz.copy()
    corrected[first,2]=lo[2]
    if not np.array_equal(corrected.min(0),lo) or not np.array_equal(corrected.max(0),hi):
        raise ValueError("Support correction changed the outer bounds")
    return corrected,dict(lowered_ring_by_m=z-lo[2],old_foot_radius_m=float(radii[foot].max()),
                          new_foot_radius_m=float(radii[first].max()),vertices_lowered=int(first.sum()))


def same_mass_properties(a,b):
    def inertia_tensor(inertia,q):
        w,x,y,z=np.asarray(q,dtype=float)/np.linalg.norm(q)
        r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                    [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                    [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        return (r*np.asarray(inertia))@r.T

    return (abs(a[0]-b[0])<=1e-7 and np.allclose(a[2],b[2],atol=1e-7,rtol=0.)
            and np.allclose(inertia_tensor(a[1],a[3]),inertia_tensor(b[1],b[3]),atol=1e-8,rtol=1e-5))


def upright_angles(quaternions):
    """Return bottle-axis tilt and horizontal label heading for unit wxyz poses."""
    q=np.asarray(quaternions,dtype=float)
    if q.ndim<1 or q.shape[-1]!=4 or not np.isfinite(q).all():
        raise ValueError("Expected finite wxyz rotations")
    n=np.linalg.norm(q,axis=-1,keepdims=True)
    if (n<=0.).any():
        raise ValueError("Zero rotation quaternion")
    w,x,y,z=np.moveaxis(q/n,-1,0)
    tilt=np.arccos(np.clip(1.-2.*(x*x+y*y),-1.,1.))
    yaw=np.arctan2(2.*(w*z+x*y),1.-2.*(y*y+z*z))
    return np.rad2deg(tilt),np.rad2deg(yaw)


def support_followup_skus(cpu_rows, baseline, already_tested):
    """Select unsolved columns with isolated evidence of a reversible support defect."""
    by_sku={r["sku"]:r for r in baseline}
    cpu_skus={r["sku"] for r in cpu_rows}
    if len(by_sku)!=len(baseline) or len(cpu_skus)!=len(cpu_rows) or not cpu_skus<=by_sku.keys():
        raise ValueError("The isolated and complete shelf rosters do not match")
    return {r["sku"] for r in cpu_rows if r["sku"] not in already_tested
            and not by_sku[r["sku"]]["completed_without_prior_row_disturbance"]
            and max(r["authored_support"]["max_tilt_deg"])>2.
            and max(r["adjusted_support"]["max_tilt_deg"])<=2.}
