"""Camera-supported Cartesian candidates, not motion or close commands."""
import numpy as np

from depth_grasp_guarded_frontlock import precontact_admission


def measured_pixels_in_slot(depth, ray, pixels, camera, slot):
    z=np.asarray(depth).ravel()
    pixels=np.asarray(pixels,dtype=int)
    if (pixels.ndim!=1 or (pixels<0).any() or (pixels>=len(z)).any()
            or ray.shape!=(*depth.shape,3)):
        raise ValueError("Support indices do not belong to the synchronized camera")
    pixels=np.unique(pixels)
    valid=(z[pixels]>0)&(z[pixels]<4000)
    point=ray.reshape(-1,3)[pixels[valid]]*(z[pixels[valid],None]*.001)
    tf=np.linalg.solve(slot,camera)
    return point@tf[:3,:3].T+tf[:3,3]


def pregrasp_candidate(envelope, height, fit, points_by_view, slot, removed):
    admission=precontact_admission(envelope,fit,removed)
    if admission!="depth_consistent":
        return dict(status=admission)
    slot=np.asarray(slot)
    fit=np.asarray(fit,float)
    if (slot.shape!=(4,4) or not np.isfinite(slot).all() or not np.allclose(slot[3],[0,0,0,1])
            or not np.allclose(slot[:3,:3].T@slot[:3,:3],np.eye(3),atol=1e-5,rtol=0)
            or not np.isclose(np.linalg.det(slot[:3,:3]),1.) or len(points_by_view)!=2
            or not .07<=height<=.40 or fit.shape!=(3,) or not np.isfinite(fit).all()
            or not np.isclose(fit[2],envelope.diameter_m*.5,rtol=0,atol=1e-6)):
        raise ValueError("Uncalibrated shelf, height or catalogue radius")
    center_z=.43*height
    counts=[]
    for points in points_by_view:
        p=np.asarray(points,float)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():
            raise ValueError("Missing finite measured surface coordinates")
        ring=np.abs(np.linalg.norm(p[:,:2]-fit[:2],axis=1)-fit[2])<=.004001
        body=p[ring&(p[:,2]>=.38*height)&(p[:,2]<=.49*height),2]
        counts.append(dict(in_band=len(body),below=int((body<center_z).sum()),
                           above=int((body>center_z).sum())))
    if not any(c["in_band"]>=8 and min(c["below"],c["above"])>=2 for c in counts):
        return dict(status="grasp_band_unobserved",support=counts)
    # Fixed shallow level candidate with the same offset convention as the expert.
    insert=np.asarray([fit[0],fit[1]-.76*fit[2],center_z])
    pre=insert-np.array([0.,.155,0.])
    world=lambda p:(slot[:3,:3]@p+slot[:3,3]).tolist()
    return dict(status="candidate_only",support=counts,pregrasp_world_m=world(pre),
                insertion_world_m=world(insert),forward_world=slot[:3,1].tolist(),
                closing_world=slot[:3,0].tolist())
