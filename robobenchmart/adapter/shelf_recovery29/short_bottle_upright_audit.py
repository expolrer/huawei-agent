"""Compare settled RGB-D geometry to the measured pre-bump shelf reference."""

import argparse
import json
from pathlib import Path

import numpy as np

from full_shelf_visual_probe import fixed_view_pairs, points_and_pixels
from radial_pose import DepthView, RadialProfile, estimate
from recovery import Rejected


def restore_sensor_depth(depth):
    """Recover the live integer-mm to float64 conversion for saved Fetch RGB-D frames."""
    raw = np.asarray(depth, dtype=float)
    mm = np.rint(raw * 1000.)
    if (raw.ndim != 2 or not np.isfinite(raw).all() or np.any(raw < 0)
            or not np.allclose(raw, mm * .001, rtol=2e-7, atol=1e-8)):
        raise ValueError("not an integer-mm sensor capture")
    return mm * .001


def read_views(path, shelf_from_world, *, match_sensor=False):
    with np.load(path, allow_pickle=False) as archive:
        views = {}
        for camera in ("head", "right_head", "wrist"):
            k = np.asarray(archive[camera + "_intrinsic_cv"], dtype=float).copy()
            k[:2, 2] -= .5
            depth=archive[camera + "_depth_m"]
            if match_sensor:
                depth=restore_sensor_depth(depth)
            views[camera] = (depth, archive[camera + "_rgb"], k,
                             shelf_from_world @ archive[camera + "_world_from_camera_cv"])
    return views


def local_pose(views, crop, model):
    points, _, _ = points_and_pixels(views, crop)
    depth = [DepthView.measured(z, k, np.linalg.inv(t)) for z, _, k, t in views.values()]
    origins = [p[3][:3, 3] for p in views.values()]
    _, _, fit = estimate(points, model, origins, must_start_upright=True, views=depth)
    return dict(fit, captured_points=len(points))


def compare_upright(before, after, nominal, model, *, lane=None, front_depth_margin=0., full_width=False):
    fixed_before, fixed_after, excluded = fixed_view_pairs(before, after)
    crop = nominal.copy()
    crop[0, 2] += .015
    # The rear row is not a replacement when the front bottle is occluded.
    crop[1, 1] = nominal[:, 1].mean()
    post_crop = crop.copy()
    if front_depth_margin:
        if (lane is None or not 0.<front_depth_margin<=.005
                or 4*front_depth_margin>nominal[1,1]-nominal[0,1]):
            raise Rejected("depth margin beyond front instance core")
        post_crop[1,1] += front_depth_margin
    if lane is not None:
        lane = np.asarray(lane, dtype=float)
        if (lane.shape != (2,3) or not np.isfinite(lane).all()
                or lane[0,0] > crop[0,0] or lane[1,0] < crop[1,0]):
            raise Rejected("missing front lane boundary")
        if full_width:
            post_crop[:,0]=lane[:,0]
        else:
            post_crop[0,0] = max(lane[0,0], crop[0,0]-.015)
            post_crop[1,0] = min(lane[1,0], crop[1,0]+.015)
    rows = {}
    for key in fixed_after:
        try:
            start = local_pose({key: fixed_before[key]}, crop, model)
            last = local_pose({key: fixed_after[key]}, post_crop, model)
        except Rejected as exc:
            rows[key] = dict(reason=str(exc))
            continue
        delta = np.asarray(last["origin_m"]) - start["origin_m"]
        pitch = float(np.rad2deg(np.arccos(np.clip(last["upright"][2], -1., 1.))))
        rows[key] = dict(pre=start, post=last, origin_delta_m=delta.tolist(), absolute_tilt_deg=pitch)
    usable = [r for r in rows.values() if "post" in r]
    verdict = dict(status="upright_identity_or_pose_unresolved", excluded_views=excluded, views=rows,
                   robot_commands=0)
    if len(usable) < 2:
        return verdict
    delta = np.asarray([r["origin_delta_m"] for r in usable])
    post_axes = np.asarray([r["post"]["upright"] for r in usable])
    position_disagreement = float(np.linalg.norm(delta[:, None] - delta, axis=2).max())
    axis_disagreement = float(np.rad2deg(np.arccos(np.clip((post_axes @ post_axes.T).min(), -1., 1.))))
    verdict.update(displacement_disagreement_m=position_disagreement, post_axis_disagreement_deg=axis_disagreement)
    if position_disagreement > .003 or axis_disagreement > 3.:
        return verdict
    verdict.update(status="upright_geometry_consistent", median_origin_delta_m=np.median(delta, axis=0).tolist(),
                   absolute_tilt_deg_range=[min(r["absolute_tilt_deg"] for r in usable),
                                            max(r["absolute_tilt_deg"] for r in usable)])
    return verdict


def sliding_profile(before,after,nominal,search,model):
    """Offline lateral displacement audit. Do not extend the depth crop toward row two."""
    from recovery import color_signature
    fit=compare_upright(before,after,nominal,model,lane=search,full_width=True)
    if fit["status"]!="upright_geometry_consistent" or not fit["absolute_tilt_deg_range"][1]<=5:
        raise Rejected("no consistent standing profile")
    centers=[]
    for phase,views in (("pre",before),("post",after)):
        rows=[]
        crop=nominal.copy()
        crop[0,2]+=.015
        crop[1,1]=nominal[:,1].mean()
        if phase=="post":
            crop[:,0]=search[:,0]
        for key,row in fit["views"].items():
            if "post" not in row:
                continue
            rows.append(row[phase]["origin_m"])
            hist=color_signature(points_and_pixels({key:views[key]},crop)[1])
            if phase=="pre":
                row["reference_hist"]=hist.tolist()
            else:
                row["overlap"]=float(np.minimum(hist,row["reference_hist"]).sum())
                if not row["overlap"]>=.8:
                    raise Rejected("displaced profile color mismatch")
        xyz=np.asarray(rows)
        if len(rows)<2 or not np.linalg.norm(np.ptp(xyz,axis=0))<=.003:
            raise Rejected("displaced profile views disagree")
        centers.append(np.median(xyz,axis=0))
    home,last=centers
    delta=last-home
    if (not np.linalg.norm(home[:2]-nominal[:,:2].mean(axis=0))<=.002
            or not abs(delta[2])<=.002 or not abs(delta[1])<=.010
            or not abs(delta[0])>.022 or not search[0,0]<last[0]<search[1,0]):
        raise Rejected("not a clear lateral slide")
    return dict(status="standing_slide_observed",motion_authorized=False,arm_commands=0,
                delta_m=delta.tolist(),home_xy_m=home[:2].tolist(),base_xy_m=last[:2].tolist(),fit=fit)


def stereo_slide(before,after,nominal,search,model):
    """Fuse sparse fixed heads for diagnosis only, with independent surface witnesses."""
    from recovery import color_signature
    from shape_skill import profile_home_views
    keys=("head","right_head")
    if any(not set(keys)<=v.keys() for v in (before,after)):
        raise Rejected("missing head pair")
    pre,post,excluded=fixed_view_pairs(before,{k:after[k] for k in keys})
    if excluded or np.linalg.norm(pre[keys[0]][3][:3,3]-pre[keys[1]][3][:3,3])<.01:
        raise Rejected("need distinct fixed cameras")
    fits=[]
    hist={}
    for index,views in enumerate((pre,post)):
        zone=nominal.copy()
        zone[0,2]+=.015
        zone[1,1]=nominal[:,1].mean()
        if index:
            zone[:,0]=search[:,0]
        pair=profile_home_views(views)
        fit=local_pose(pair,zone,model)
        axis=np.asarray(fit["upright"])
        if not axis[2]>=np.cos(np.deg2rad(5)) or not abs(fit["origin_m"][2]-nominal[0,2]-.004)<=.002:
            raise Rejected("inconsistent standing support")
        fit["witness"]={}
        for k in keys:
            pts,rgb,_=points_and_pixels({k:pair[k]},zone)
            d=pts-fit["origin_m"]
            z=d@axis
            if len(z)<35 or not np.ptp(z)>=.5*model.z[-1]:
                raise Rejected("too few sidewall measurements")
            error=abs(np.linalg.norm(np.cross(d,axis),axis=1)-np.interp(z,model.z,model.radius))
            p90=float(np.percentile(error,90))
            color=color_signature(rgb)
            overlap=float(np.minimum(hist.setdefault(k,color),color).sum())
            if not (p90<=.001 and overlap>=.8):
                raise Rejected("inconsistent sidewall or color")
            fit["witness"][k]=dict(points=len(z),p90_m=p90,overlap=overlap)
        fits.append(fit)
    home,last=(np.asarray(f["origin_m"]) for f in fits)
    delta=last-home
    if (not np.linalg.norm(home[:2]-nominal[:,:2].mean(axis=0))<=.002
            or not abs(delta[2])<=.002 or not abs(delta[1])<=.010
            or not abs(delta[0])>.022 or not search[0,0]<last[0]<search[1,0]):
        raise Rejected("not a clear lateral slide")
    return dict(status="stereo_slide_observed",motion_authorized=False,arm_commands=0,
                delta_m=delta.tolist(),fits=fits)


def slide_return_screen(after,nominal,model,slide):
    """Check rear-row clearance from fresh depth, not an assumed occupied slot."""
    from shape_skill import profile_home_views
    if (slide.get("status")!="stereo_slide_observed" or slide.get("motion_authorized") is not False
            or not {"head","right_head","wrist"}<=after.keys()):
        raise Rejected("missing observed slide or rear camera")
    home,start=(np.asarray(f["origin_m"],float)[:2] for f in slide["fits"])
    radius=float(np.max(model.radius))
    zone=nominal.copy()
    zone[0,2]+=.015
    zone[:,1]=nominal[:,1].mean()+radius*np.array([.8,2.4])
    views=profile_home_views(after)
    centers=[]
    for keys in (("head","right_head"),("wrist","right_head"),("head","wrist")):
        if not np.linalg.norm(views[keys[0]][3][:3,3]-views[keys[1]][3][:3,3])>.01:
            raise Rejected("duplicate rear observations")
        pair={k:views[k] for k in keys}
        fit=local_pose(pair,zone,model)
        center=np.asarray(fit["origin_m"])
        if (not fit["upright"][2]>=np.cos(np.deg2rad(5))
                or not abs(center[2]-nominal[0,2]-.004)<.002
                or not abs(center[0]-home[0])<.005
                or not 1.8*radius<center[1]-home[1]<2.4*radius):
            raise Rejected("second row support or identity unresolved")
        centers.append(center[:2])
    if not np.linalg.norm(np.ptp(centers,axis=0))<=.002:
        raise Rejected("rear view pairs disagree")
    return slide_clearance(home,start,np.array(centers),radius)


def slide_clearance(home,start,centers,radius):
    """Planar screen only. Stay within placement bounds without crossing the row behind."""
    if (np.shape(home)!=(2,) or np.shape(start)!=(2,) or np.shape(centers)!=(3,2)
            or not np.isfinite(np.vstack((home,start,centers))).all()
            or not .01<radius<.07 or not abs(start[0]-home[0])>.022):
        raise Rejected("invalid lateral return")
    report=dict(status="no_clear_slide",motion_authorized=False,arm_commands=0,
                rear_xy_m=centers.tolist(),trials=[])
    for offset in (0.,-.002,-.004,-.006):
        goal=home+np.array([np.sign(start[0]-home[0])*.015,offset])
        direction=goal-start
        t=np.clip((centers-start)@direction/(direction@direction),0.,1.)
        gap=float(np.min(np.linalg.norm(centers-start-t[:,None]*direction,axis=1))-2*radius)
        report["trials"].append(dict(goal_xy_m=goal.tolist(),gap_m=gap))
        if gap>.004:
            report.update(status="slide_requires_arm_sweep",from_xy_m=start.tolist(),
                          goal_xy_m=goal.tolist(),translation_m=direction.tolist(),gap_m=gap)
            break
    return report


def displaced_upright(before,after,nominal,search,model):
    """Distinguish a translated standing can from a fall using two fixed depth views."""
    from supported_center import shifted_front_can
    from full_shelf_visual_probe import points_and_pixels
    from radial_pose import barrel_band
    from shape_skill import profile_home_views,placement_profile
    from scipy.optimize import least_squares
    if (not hasattr(model,"z") or not hasattr(model,"radius")
            or any(not isinstance(v,dict) or not {"head","right_head"}<=v.keys() for v in (before,after))
            or any(np.shape(b)!=(2,3) or not np.isfinite(b).all() for b in (nominal,search))):
        raise Rejected("incomplete displaced package observation")
    if not placement_profile(model)["barrel"]:
        raise Rejected("no straight barrel")
    audit={}
    shifted_front_can(before,after,nominal,search,model,audit)
    zone=nominal.copy()
    band,r=barrel_band(model)
    floor=nominal[0,2]+.004
    zone[:,0]=search[:,0]
    zone[0,1]=search[0,1]
    zone[1,1]=nominal[:,1].mean()
    zone[:,2]=floor+band
    mid=band.mean()
    radius=np.median(r)
    from recovery import color_signature
    hist=[]
    anchors=[]
    for phase,views in (("before",before),("after",after)):
        origins=[]
        colors=[]
        for key,row in audit[phase].items():
            pts,rgb,_=points_and_pixels(profile_home_views({key:views[key]}),zone)
            colors.append(rgb)
            z=pts[:,2]-floor
            if np.ptp(z)<.4*model.z[-1]:
                raise Rejected("insufficient vertical barrel coverage")
            def residual(v):
                axis=np.r_[v[2:],1.]
                offset=pts-np.r_[v[:2],floor+mid]
                lengths=np.linalg.norm(np.cross(offset,axis),axis=1)/np.linalg.norm(axis)
                return lengths-radius
            fit=least_squares(residual,np.r_[row["xy_m"],0.,0.],loss="soft_l1",f_scale=.0005)
            tilt=float(np.degrees(np.arctan(np.linalg.norm(fit.x[2:]))))
            bottom=fit.x[:2]-mid*fit.x[2:]
            row.update(axis_tilt_deg=tilt,base_xy_m=bottom.tolist())
            if (not fit.success or not np.isfinite(fit.x).all() or not tilt<=3. or not np.percentile(abs(fit.fun),90)<=.001
                    or not np.linalg.norm(bottom-row["xy_m"])<=.002):
                raise Rejected("unconfirmed upright sidewall")
            origins.append(bottom)
        if not np.linalg.norm(origins[0]-origins[1])<=.002:
            raise Rejected("shifted base views disagree")
        hist.append(color_signature(np.concatenate(colors)))
        anchors.append(np.mean(origins,axis=0))
    if not np.all(abs(anchors[0]-nominal[:,:2].mean(axis=0))<=.002):
        raise Rejected("wrong reference column")
    similarity=float(np.minimum(*hist).sum())
    if not similarity>=.8:
        raise Rejected("unconfirmed displaced package color")
    delta=anchors[1]-anchors[0]
    if not np.any(abs(delta)>[.022,.012]):
        raise Rejected("displacement not clearly outside placement tolerance")
    result=dict(status="upright_outside_slot",motion_authorized=False,
                home_xy_m=anchors[0].tolist(),base_xy_m=anchors[1].tolist(),
                delta_m=delta.tolist(),stereo=audit,color_overlap=similarity)
    # Same-column stock shares a profile. Exclude the shifted front silhouette.
    from supported_center import displaced_barrel
    rear=nominal.copy()
    rear[:,2]=floor+band
    rear[:,0]+=[-.004,.004]
    rear[:,1]=anchors[0][1]+radius*np.array([.8,2.4])
    rows=result["rear_views"]={}
    for key in ("head","right_head"):
        pts=points_and_pixels(profile_home_views({key:after[key]}),rear)[0]
        xy=pts[:,:2]
        xy=xy[np.linalg.norm(xy-anchors[1],axis=1)>np.max(model.radius)+.002]
        try:
            rows[key]=displaced_barrel(xy,radius)
        except Rejected as exc:
            rows[key]=dict(points=len(xy),reason=str(exc))
    result["envelope_radius_m"]=float(np.max(model.radius))
    return result


def rear_sidewall_review(after,nominal,model,assessment):
    """Offline-only independent rear-can estimates, never replace the live stereo checks."""
    from radial_pose import barrel_band
    from supported_center import displaced_barrel
    from shape_skill import profile_home_views
    from full_shelf_visual_probe import points_and_pixels
    band,r=barrel_band(model)
    radius=float(np.median(r))
    report=dict(motion_authorized=False,arm_commands=0,views={},status="unresolved")
    if (assessment.get("status")!="upright_outside_slot" or assessment.get("motion_authorized") is not False
            or np.ptp(r)>=.0001 or not {"head","right_head","wrist"}<=after.keys()):
        return report
    home=np.asarray(assessment["home_xy_m"])
    front=np.asarray(assessment["base_xy_m"])
    box=nominal.copy()
    box[:,0]+=[-.004,.004]
    box[:,1]=home[1]+radius*np.array([.8,2.4])
    box[:,2]=nominal[0,2]+.004+band
    for key in ("head","right_head","wrist"):
        pts=points_and_pixels(profile_home_views({key:after[key]}),box)[0]
        xy=pts[:,:2]
        xy=xy[np.linalg.norm(xy-front,axis=1)>np.max(model.radius)+.002]
        row=report["views"][key]=dict(points=len(xy),span_m=float(np.ptp(xy[:,0])) if len(xy) else 0.)
        try:
            row.update(displaced_barrel(xy,radius))
        except Rejected as exc:
            row["reason"]=str(exc)
    left,wrist=(report["views"][k] for k in ("head","wrist"))
    if "xy_m" not in left or "xy_m" not in wrist:
        return report
    report["baseline_m"]=float(np.linalg.norm(after["head"][3][:3,3]-after["wrist"][3][:3,3]))
    if not report["baseline_m"]>.01:
        return report
    report["difference_m"]=float(np.linalg.norm(np.subtract(left["xy_m"],wrist["xy_m"])))
    if not report["difference_m"]<=.001:
        return report
    right=report["views"]["right_head"]
    if "xy_m" in right and any(not np.linalg.norm(np.subtract(right["xy_m"],row["xy_m"]))<=.001
                               for row in (left,wrist)):
        report["status"]="conflicting_right_view"
        return report
    plan=recenter_precheck(assessment)
    goal=np.asarray(plan["goal_xy_m"])
    path=goal-front
    centers=np.array([row["xy_m"] for row in report["views"].values() if "xy_m" in row])
    t=np.clip((centers-front)@path/(path@path),0,1)
    gap=np.linalg.norm(centers-front-t[:,None]*path,axis=1)-2*np.max(model.radius)
    report.update(status="fitted",minimum_gap_m=float(gap.min()),goal_xy_m=goal.tolist())
    return report


def rear_path_review(start,goal,rows,radius):
    """Planar can envelopes only; never grants arm motion."""
    review=dict(status="rear_unresolved",motion_authorized=False)
    centers=[rows.get(key,{}).get("xy_m") for key in ("head","right_head")]
    if any(c is None for c in centers) or not np.isfinite(radius) or radius<=0:
        return review
    centers=np.asarray(centers,float)
    if (centers.shape!=(2,2) or not np.isfinite(centers).all()
            or np.linalg.norm(centers[0]-centers[1])>.001):
        return review
    path=np.subtract(goal,start)
    if not np.isfinite(path).all() or not path@path>0:
        return review
    t=np.clip((centers-start)@path/(path@path),0,1)
    gap=float(np.min(np.linalg.norm(centers-start-t[:,None]*path,axis=1))-2*radius)
    return dict(review,status="rear_margin_blocked" if gap<=.002 else "rear_projection_clear",
                gap_m=gap)


def recenter_precheck(assessment):
    """Propose the shortest translation into the original slot with a 2 mm reserve."""
    from recovery_acceptance import placement_bounds
    if assessment.get("status")!="upright_outside_slot" or assessment.get("motion_authorized") is not False:
        raise Rejected("missing displaced upright observation")
    xy=np.asarray(assessment["base_xy_m"],float)
    bounds=np.array(placement_bounds(assessment["home_xy_m"]))
    if xy.shape!=(2,) or not np.isfinite(xy).all():
        raise Rejected("missing shifted base")
    if not np.any((xy<bounds[:,0]-.002)|(xy>bounds[:,1]+.002)):
        raise Rejected("not clearly outside the original slot")
    goal=np.clip(xy,bounds[:,0]+.002,bounds[:,1]-.002)
    return dict(status="upright_recenter_needs_sweep",motion_authorized=False,arm_commands=0,
                rear=rear_path_review(xy,goal,assessment.get("rear_views",{}),
                                      assessment.get("envelope_radius_m",0.)),
                from_xy_m=xy.tolist(),goal_xy_m=goal.tolist(),translation_m=(goal-xy).tolist())


def slot_depth_delta(before,after,nominal):
    """Audit both vacated and newly occupied rays. Never substitute for a pose fit."""
    pre,post,excluded=fixed_view_pairs(before,after)
    box=np.array(nominal,float)
    if (excluded or set(pre)!={"head","right_head","wrist"} or box.shape!=(2,3)
            or not np.isfinite(box).all() or not np.all(box[1]>box[0])):
        raise Rejected("incomplete fixed camera comparison")
    box[0,2]+=.015
    def mask(view):
        d,_,k,t=view
        y,x=np.nonzero(np.isfinite(d)&(d>0))
        rays=np.linalg.solve(k,np.stack((x,y,np.ones(len(x)))))
        xyz=(rays*d[y,x]).T@t[:3,:3].T+t[:3,3]
        m=np.zeros_like(d,dtype=bool)
        m[y,x]=np.all((xyz>=box[0])&(xyz<=box[1]),axis=1)
        return m
    rows={}
    for key in sorted(pre):
        a,b=pre[key][0],post[key][0]
        if a.shape!=b.shape:
            raise Rejected("changed depth frame shape")
        old,new=mask(pre[key]),mask(post[key])
        union=old|new
        valid=union&np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
        delta=np.abs(a[valid].astype(float)-b[valid])
        rows[key]=dict(before=int(old.sum()),after=int(new.sum()),union=int(union.sum()),
                       invalid=int(union.sum()-valid.sum()),changed=int(np.count_nonzero(delta)),
                       max_delta_m=float(delta.max()) if delta.size else None)
    return dict(views=rows,motion_authorized=False)


def assess_after_contact(before, after, nominal, search, model, *, stereo_reference=False,
                         quiet_retreat=False):
    """Use RGB-D only. Ambiguous views must not trigger a blind reach."""
    from short_bottle_trial96 import outward_refit
    from short_bottle_upright_push import shoulder_reference, stationary_can_reference
    upright = compare_upright(before,after,nominal,model)
    result = dict(status="require_new_view",upright=upright,motion_authorized=False)
    try:
        shoulder_reference(upright)
        if all(np.linalg.norm(upright["views"].get(k,{}).get("origin_delta_m",[np.inf]))<=.0015
               for k in ("head","right_head","wrist")):
            return dict(result,status="upright_no_visible_displacement")
        views=upright["views"]
        if (quiet_retreat and views.get("wrist")=={"reason":"insufficient trusted depth"}
                and not upright.get("excluded_views") and upright["post_axis_disagreement_deg"]<=1.
                and all(views.get(k,{}).get("absolute_tilt_deg",np.inf)<=1.
                        and np.linalg.norm(views[k]["origin_delta_m"])<=.001
                        for k in ("head","right_head"))):
            from shape_skill import family
            if family(np.asarray(model.radius))=="can":
                audit=result["paired_head_recheck"]={}
                try:
                    stationary_can_reference(before,after,nominal,model,audit)
                except Rejected as exc:
                    audit["reason"]=str(exc)
                else:
                    return dict(result,status="upright_no_visible_displacement")
    except Rejected:
        pass
    # Sparse cans may be observable jointly but not in any single camera.
    if (stereo_reference and upright["status"]=="upright_identity_or_pose_unresolved"
            and not any("post" in row for row in upright["views"].values())):
        audit=result["stereo_recheck"]={}
        try:
            stationary_can_reference(before,after,nominal,model,audit)
        except Rejected as exc:
            audit["reason"]=str(exc)
        else:
            return dict(result,status="upright_no_visible_displacement")
    try:
        return dict(result,**displaced_upright(before,after,nominal,search,model))
    except Rejected as exc:
        result["displaced_check"]=str(exc)
    if quiet_retreat and before and after:
        try:
            result["depth_audit_only"]=slot_depth_delta(before,after,nominal)
        except (Rejected,np.linalg.LinAlgError) as exc:
            result["depth_audit_only"]=dict(reason=str(exc),motion_authorized=False)
    try:
        observation,_,_ = outward_refit(before,after,nominal,search,model)
    except Rejected as exc:
        return dict(result,reason=str(exc))
    result["observation"] = observation
    axis = np.asarray(observation.get("catalog_pose",{}).get("upright",[]))
    if (observation["status"]=="candidate_observed" and axis.shape==(3,)
            and np.isfinite(axis).all() and abs(np.linalg.norm(axis)-1)<1e-4):
        result["tilt_deg"] = float(np.degrees(np.arccos(np.clip(axis[2],-1.,1.))))
        if result["tilt_deg"]>8.:
            result["status"] = "righting_candidate_needs_verification"
    return result


def front_water_refit(before, after, nominal, model):
    """Recover a small displacement from visible first-row surfaces, not just changed rays."""
    from recovery import color_ranked_component, color_signature
    from scipy.spatial import cKDTree

    original, current, excluded = fixed_view_pairs(before, after)
    if excluded or set(current) != {"head", "right_head", "wrist"} or not .229 <= model.z[-1] <= .233:
        raise Rejected("water reference requires three fixed cameras and the water profile")
    # Match read_views: point ordering affects component selection and the fitted surface.
    order = ("head", "right_head", "wrist")
    original = {key: original[key] for key in order}
    current = {key: current[key] for key in order}
    comparison = compare_upright(original, current, nominal, model)
    if (comparison["status"] != "upright_geometry_consistent"
            or not all("post" in r for r in comparison["views"].values())):
        raise Rejected("water reference lacks three consistent depth fits")
    crop = nominal.copy()
    crop[0, 2] += .015
    crop[1, 1] = nominal[:, 1].mean()
    _, previous, _ = points_and_pixels(original, crop)
    points, colors, pixels = points_and_pixels(current, crop)
    chosen, ranks = color_ranked_component(points, colors, color_signature(previous))
    if chosen is None:
        raise Rejected("front water component has ambiguous color")
    indices = np.unique(cKDTree(points).query(chosen)[1])
    views = [DepthView.measured(z, k, np.linalg.inv(t)) for z, _, k, t in current.values()]
    origins = [v[3][:3, 3] for v in current.values()]
    _, _, fit = estimate(points[indices], model, origins, must_start_upright=True, views=views)
    axis = np.asarray(fit["upright"])
    delta = points[indices] - fit["origin_m"]
    z = delta @ axis
    radius = np.linalg.norm(delta - z[:, None] * axis, axis=1)
    selected = [pixels[i] for i in indices[model.residual(np.c_[z, radius]) < .005]]
    if len(selected) < 65 or {r[0] for r in selected} != set(current):
        raise Rejected("not enough measured surface in all three cameras")
    return dict(status="water_multiview_refit", catalog_pose=fit, ranks=ranks,
                surface_pixels=len(selected), comparison=comparison), selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    model = RadialProfile.from_glb(args.asset)
    for root in args.roots:
        summary = json.loads((root / "full_shelf_visual_readback.json").read_text())
        trial, = summary["trials"]
        frame = np.asarray(trial["shelf_from_world"], dtype=float)
        captures = root / (trial["case"] + "_" + trial["impulse"])
        initial = read_views(captures / "upright.npz", frame)
        nominal = np.asarray(trial["nominal_box_shelf_m"], dtype=float)
        verdict = compare_upright(initial, read_views(captures / "disturbed_080.npz", frame), nominal, model)
        print(json.dumps(dict(case=root.name, result=verdict), allow_nan=False))


if __name__ == "__main__":
    main()
