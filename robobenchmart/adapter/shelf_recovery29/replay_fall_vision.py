"""CPU-only replay. Never return offline target truth to the perception pipeline."""
from pathlib import Path
import json
import numpy as np

from fallen_transfer import fresh_entry, read_views, RadialProfile, Rejected, changed, direction_sign, vacated_front_evidence
from scipy.optimize import least_squares
from full_shelf_visual_probe import package_asset, fixed_view_pairs
from recovery import foreground
from full_shelf_recovery_probe import ARCHIVE_ALIASES


def lean_candidate(points, bounds, model, sign):
    """Tilted catalog surface supported by the deck; no simulator pose inputs."""
    if len(points)<65 or sign not in (-1,1) or not np.isfinite(points).all():
        raise Rejected("missing tilt observations")
    center=bounds.mean(axis=0)
    radius=model.radius.max()
    height=model.z[-1]
    def pose(x):
        dx,dy,tilt,yaw=x
        axis=np.array([sign*np.cos(yaw)*np.sin(tilt),np.sin(yaw)*np.sin(tilt),np.cos(tilt)])
        support=np.max(model.radius*np.sin(tilt)-model.z*np.cos(tilt))
        return np.array([center[0]+dx,center[1]+dy,bounds[0,2]+.004+support]),axis
    def error(x):
        origin,axis=pose(x)
        delta=points-origin
        axial=delta@axis
        return model.residual(np.column_stack((axial,np.linalg.norm(delta-axial[:,None]*axis,axis=1))))
    fits=[]
    for degrees in (30,45,60,75):
        fit=least_squares(error,[sign*.5*radius,0,np.deg2rad(degrees),0],
            bounds=([-radius,-radius,.32,-.65],[radius,radius,1.44,.65]),
            loss="cauchy",f_scale=.003,max_nfev=100)
        origin,axis=pose(fit.x)
        inliers=points[fit.fun<.003]
        if (fit.success and len(inliers)>=max(65,.55*len(points))
                and np.ptp(inliers@axis)>.6*height):
            fits.append((len(inliers),origin,axis))
    if not fits:
        raise Rejected("insufficient tilted-profile evidence")
    count,base,axis=max(fits,key=lambda p:p[0])
    for n,p,u in fits:
        if n>=.95*count and (np.linalg.norm(p-base)>.004 or u@axis<np.cos(np.deg2rad(3))):
            raise Rejected("ambiguous tilted profile")
    return dict(origin_m=base.tolist(),upright=axis.tolist()),count


def predict(folder, trial, assets):
    if trial["active_view"].get("status")=="front_identity_unresolved":
        raise Rejected("identity unresolved")
    case=trial["case"]
    sku={v:k for k,v in ARCHIVE_ALIASES.items()}.get(case,case)
    profile=RadialProfile.from_glb(package_asset(assets,sku))
    frame=np.asarray(trial["shelf_from_world"])
    bounds=np.asarray(trial["nominal_box_shelf_m"])
    before=read_views(folder/"upright.npz",frame)
    after=read_views(folder/"disturbed_100.npz",frame)
    vacated_front_evidence(before,after,bounds)
    try:
        fit,pixels=fresh_entry(before,after,bounds,profile,folder,frame)
        return fit["catalog_pose"],len(pixels),"side"
    except Rejected as exc:
        if str(exc) not in ("short axial span","no consistent supported fit"):
            raise
    r,h=profile.radius.max(),profile.z[-1]
    early=[read_views(folder/f"early_{i:03}.npz",frame) for i in range(1,5)]
    early.append(read_views(folder/"disturbed_005.npz",frame))
    sign=direction_sign(before,early,bounds,h,r)
    box=bounds.copy()
    box[:,0]=np.sort(bounds[:,0].mean()+sign*np.array([-.8*r,h+2*r]))
    box[:,1]=bounds[:,1].mean()+r*np.array([-2.5,1.25])
    box[0,2]+=.010
    fit,count=lean_candidate(changed(before,after,box),bounds,profile,sign)
    old,stable,_=fixed_view_pairs(before,after)
    confirmed=[]
    for name,(depth,_,k,t) in stable.items():
        background=np.where(old[name][0]>depth+.008,depth+.05,depth)
        pts,_=foreground(depth+.0005,background,k,t,box,with_pixels=True)
        rel=pts-fit["origin_m"]
        axial=rel@fit["upright"]
        radial=np.linalg.norm(rel-axial[:,None]*fit["upright"],axis=1)
        good=profile.residual(np.column_stack((axial,radial)))<.003
        if good.sum()>=20 and np.ptp(axial[good])>.35*h:
            confirmed.append(name)
    if len(confirmed)<2:
        raise Rejected("tilt needs two stable camera views")
    return fit,count,"lean_offline"


def score(folder, pose):
    truth=json.loads((folder/"posthoc_geometry.json").read_bytes())
    target=np.asarray(truth["poses"][truth["target"]])
    angle=np.degrees(np.arccos(np.clip(target[:3,2] @ pose["upright"],-1.,1.)))
    error=np.linalg.norm(target[:3,3]-pose["origin_m"])
    return round(float(angle),2),round(float(error)*1000,2)


def audit_rows(root,assets):
    from audit_shape_falls import below_deck,inspect_trial
    data=json.loads((root/"full_shelf_visual_readback.json").read_bytes())
    for trial in data["trials"]:
        case=trial["case"]
        folder=root/(case+"_tip")
        row=dict(case=case,slot=trial["slot"],motion_authorized=False)
        try:
            pose,count,method=predict(folder,trial,assets)
        except Rejected as exc:
            row.update(method="reject",reason=str(exc))
        else:
            angle,position=score(folder,pose)
            row.update(method=method,pixels=count,axis_deg=angle,origin_mm=position)
        row.update(below_deck=below_deck(trial,folder),contacts=inspect_trial(trial,root))
        row["height_evidence"]=("mesh" if (folder/"posthoc_geometry.json").exists()
                                else "root_plus_diagonal" if row["below_deck"] else "unknown")
        yield row


def run(root,assets):
    for row in audit_rows(root,assets):
        print(json.dumps(row,allow_nan=False),flush=True)


if __name__=="__main__":
    import sys
    run(Path("vision"),Path(sys.argv[1]))
