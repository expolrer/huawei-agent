"""Offline RGB-D endpoint association; no simulator body pose or actuator input."""

import numpy as np

from full_shelf_visual_probe import fixed_view_pairs, points_and_pixels
from radial_pose import AmbiguousFit, DepthView, estimate
from recovery import Rejected


def upright_can_reference(before, nominal, profile):
    """Offline simulator check: upright on the calibrated deck, independent views."""
    from scipy.optimize import least_squares
    from full_shelf_temporal_track import radial_depth
    if not {"head", "right_head", "wrist"}.issubset(before):
        raise Rejected("missing calibrated coffee views")
    pose = np.eye(4)
    pose[:2,3] = nominal[:,:2].mean(0)
    pose[2,3] = nominal[0,2] + .004
    views, centers = {}, []
    for name in ("head","right_head","wrist"):
        z, _, k, cam = before[name]
        if any(np.linalg.norm(cam[:3,3]-v) < .01 for v in centers):
            raise Rejected("duplicate coffee viewpoint")
        centers.append(cam[:3,3])
        def project(offset):
            t = pose.copy()
            t[:2,3] += offset*.001
            return radial_depth(profile,t,z.shape,k,cam)
        image = project(np.zeros(2))
        y,x = np.where(np.isfinite(image) & np.isfinite(z) & (z>.08))
        delta = 1000*(z[y,x]+.0005-image[y,x])
        keep = abs(delta)<3
        if keep.sum()<40 or keep.mean()<.90:
            raise Rejected("insufficient coffee surface agreement")
        def audit_depth(offset):
            # A radial silhouette can cross a boundary pixel without filling it.
            t = pose.copy()
            t[:2,3] += offset*.001
            projected = project(offset)
            conflict = np.isfinite(projected) & (z>.08) & (z+.0005-projected>.006)
            if not conflict.any():
                return 0
            interior = conflict.copy()
            for dx,dy in ((-.5,0),(.5,0),(0,-.5),(0,.5)):
                k2 = k.copy()
                k2[:2,2] += [dx,dy]
                interior &= np.isfinite(radial_depth(profile,t,z.shape,k2,cam))
            if interior.any():
                raise Rejected("coffee surface contradicts free space")
            return int(conflict.sum())
        nominal_edges = audit_depth(np.zeros(2))
        y,x = y[keep],x[keep]
        if np.max(abs(z[y,x]*1000-np.rint(z[y,x]*1000)))>.002:
            raise Rejected("expected simulator depth bins")
        def error(u):
            return np.clip(1000*(z[y,x]+.0005-project(u)[y,x]),-3,3)
        fits = []
        for parity in (0,1,2):
            use = (x+y)%2 != parity
            if use.sum()<16:
                raise Rejected("missing coffee split")
            fit = least_squares(lambda u:error(u)[use], np.zeros(2), bounds=(-2.,2.), loss="soft_l1",
                jac=lambda u:np.stack([(error(u+j)-error(u-j))/.04 for j in np.eye(2)*.02],1)[use])
            p90 = np.percentile(abs(error(fit.x)[~use if parity<2 else use]),90)
            if not (fit.success and np.linalg.cond(fit.jac)<10 and p90<=.75 and max(abs(fit.x))<1.99):
                raise Rejected("unresolved coffee reference")
            fits.append(dict(offset_mm=fit.x.tolist(), p90_mm=float(p90)))
        views[name] = dict(pixels=len(y),fits=fits, nominal_edges=nominal_edges,
                           fitted_edges=audit_depth(fit.x))
    offsets = np.array([[f["offset_mm"] for f in v["fits"]] for v in views.values()])
    if np.max(np.ptp(offsets.reshape(-1,2),axis=0))>.5:
        raise Rejected("coffee views disagree")
    xy = pose[:2,3] + offsets[:,-1,:]*.001
    return dict(views=views, xy_m=xy.tolist(), depth_span_m=[float(xy[:,1].min()),float(xy[:,1].max())])


def apply_center_change(predicted, now, shift_wrist):
    if shift_wrist is not None:
        shift = np.asarray(shift_wrist,dtype=float)
        if shift.shape!=(3,) or not np.linalg.norm(shift)<=.0006:
            raise Rejected("invalid wrist center change")
        predicted[:3,3] += now[:3,:3] @ shift


def paired_hover_witness(aisle_camera, aisle_fit, current, fit, profile, *, shift_wrist=None):
    """Screen an airborne can using a verified prior wrist pose and two fixed depth views."""
    from full_shelf_temporal_track import radial_depth
    if (aisle_fit.get("status") != "held_profile_consistent"
            or aisle_fit["wrist"]["status"] != "wrist_pose_confirmed_against_offsets"
            or not {"head","right_head","wrist"}.issubset(current)):
        raise Rejected("missing independent coffee observations")
    check = fit.get("wrist",{})
    if (check.get("status") != "wrist_pose_ambiguous" or not check["nominal"]["passed"]
            or not fit["position_spread_mm"] <= .75 or not fit["angle_spread_deg"] <= .5
            or not fit["tilt_deg"] <= 3 or check["nominal"]["matching"] < 240):
        raise Rejected("not a resolved near-field coffee profile")
    alternatives = check["alternatives"]
    if {(a["axis"],a["offset_m"]) for a in alternatives} != {(i,d) for i in range(3) for d in (-.006,.006)}:
        raise Rejected("missing wrist controls")
    for alt in alternatives:
        if alt["score"] is None or not check["nominal"]["score"]-alt["score"] >= (1 if alt["axis"]==2 else 30):
            raise Rejected("wrist does not favor the current can")
    now = current["wrist"][3]
    pose = np.asarray(fit["pose"])
    prediction = now @ np.linalg.solve(aisle_camera,np.asarray(aisle_fit["pose"]))
    apply_center_change(prediction,now,shift_wrist)
    shift = float(np.linalg.norm(pose[:3,3]-prediction[:3,3]))
    angle = float(np.degrees(np.arccos(np.clip(pose[:3,2]@prediction[:3,2],-1.,1.))))
    if not (np.linalg.norm(now[:3,3]-aisle_camera[:3,3])>.02 and shift<=.0005 and angle<=.5):
        raise Rejected("coffee wrist propagation mismatch")
    scores = fixed_height_check(current,pose,profile)
    return dict(status="paired_airborne_geometry_only",shift_m=shift,angle_deg=angle,head_hits=scores)


def fixed_height_check(current,pose,profile,*,grounded=False):
    from full_shelf_temporal_track import radial_depth
    centers = [current[k][3][:3,3] for k in ("head","right_head","wrist")]
    if not all(np.linalg.norm(p-q)>.02 for i,p in enumerate(centers) for q in centers[:i]):
        raise Rejected("duplicate camera baseline")
    scores = {}
    for name in ("head","right_head"):
        z,_,k,cam = current[name]
        valid = np.isfinite(z)&(z>.08)
        if not valid.any() or not np.max(abs(z[valid]*1000-np.rint(z[valid]*1000)))<=.002:
            raise Rejected("invalid simulation depth")
        counts = []
        for dz in ((0.,-.006,.006,-.001,.001) if grounded else (0.,-.006,.006)):
            t = pose.copy()
            t[2,3] += dz
            expected = radial_depth(profile,t,z.shape,k,cam)
            error = z+.0005-expected
            visible = valid & np.isfinite(expected) & (error>=-.0035)
            hits = int((visible & (abs(error)<=.001)).sum())
            if dz==0 and (hits<25 or hits!=visible.sum()):
                raise Rejected("inconsistent fixed camera support")
            counts.append(hits)
        if min(counts[0]-v for v in counts[1:3])<6 or any(counts[0]-v<4 for v in counts[3:]):
            raise Rejected("fixed camera height ambiguous")
        scores[name] = counts
    if sum(x[0] for x in scores.values())<65:
        raise Rejected("insufficient combined coffee evidence")
    return scores


def grounded_can_witness(views, fit, estimate, preview, profile, support, deck_z, bounds, *, shift_wrist=None):
    """Confirm both propagated poses against fresh depth, before allowing unloading."""
    from wine_landing29 import release_floor_gate
    check = fit.get("wrist",{})
    prior = preview["aisle"]["refinement"]
    if (not {"head","right_head","wrist"}.issubset(views)
            or prior["status"]!="held_profile_consistent"
            or prior["wrist"]["status"]!="wrist_pose_confirmed_against_offsets"
            or check.get("status")!="wrist_pose_ambiguous" or not check["nominal"]["passed"]
            or not (check["nominal"]["matching"]>=240 and fit["tilt_deg"]<=.25
                    and fit["position_spread_mm"]<=.75 and fit["angle_spread_deg"]<=.5)):
        raise Rejected("missing grounded can observations")
    scores = {(x["axis"],x["offset_m"]):x["score"] for x in check["alternatives"]}
    for axis in range(3):
        for dz in (-.006,.006):
            value = scores.get((axis,dz))
            if value is None or not check["nominal"]["score"]-value >= (0 if axis==2 else 30):
                raise Rejected("wrist contradicts grounded can")
    old = np.asarray(preview["aisle_camera"])
    now = views["wrist"][3]
    predicted = now @ np.linalg.solve(old,np.asarray(prior["pose"]))
    apply_center_change(predicted,now,shift_wrist)
    if not (np.linalg.norm(now[:3,3]-old[:3,3])>.02 and
            np.linalg.norm(predicted[:3,3]-estimate[:3,3])<=.0005):
        raise Rejected("grounded references disagree")
    wrist = np.asarray(fit["pose"])
    evidence = {}
    for key,t in (("aisle",predicted),("level",estimate),("wrist",wrist)):
        if not (np.linalg.norm(t[:3,3]-wrist[:3,3])<=.0005 and
                all(lo<=v<=hi for (lo,hi),v in zip(bounds,t[:2,3],strict=True))):
            raise Rejected("grounded pose outside original slot or wrist estimate")
        floor = release_floor_gate(t,support,-.25117233395576477,deck_z)
        evidence[key] = dict(pose=t.tolist(),gap_m=floor["lowest_deck_relative_m"])
        if key!="wrist":
            evidence[key]["hits"] = fixed_height_check(views,t,profile,grounded=True)
    return evidence


def associate(previous, candidates, height):
    accepted = []
    for row in candidates:
        origin = np.asarray(row["origin_m"])
        axis = np.asarray(row["upright"])
        if not (row["coverage"] >= .9 and row["error_m"] <= .002
                and len(row["views"]) >= 2 and all(v["conflict_rate"] <= .16 for v in row["views"])
                and abs(np.linalg.norm(axis)-1) < .0001):
            continue
        if (np.linalg.norm(origin-previous[0]) <= height*.4
                and axis @ previous[1] >= np.cos(np.deg2rad(70))):
            accepted.append((origin, axis, row))
    if not accepted:
        raise Rejected("no continuous base")
    origin, axis, row = min(accepted, key=lambda v: v[2]["error_m"])
    if any(np.linalg.norm(o-origin) > .012 or axis @ a < .98 for o,a,_ in accepted):
        raise Rejected("multiple base tracks")
    return origin, axis, row


def verify_far_end(views, fit, profile):
    from full_shelf_temporal_track import radial_depth
    from payload_geometry import visual_matrix
    pose = visual_matrix(fit)
    result = {}
    for name, (depth, _, k, cam) in views.items():
        rendered = radial_depth(profile, pose, depth.shape, k, cam)
        y, x = np.where(np.isfinite(rendered) & np.isfinite(depth) & (depth > .08))
        points = (np.c_[x,y,np.ones(len(x))] @ np.linalg.inv(k).T) * rendered[y,x,None]
        points = points @ cam[:3,:3].T + cam[:3,3]
        end = (points-pose[:3,3]) @ pose[:3,2] > profile.z[-1]-.025
        residual = depth[y,x]+.0005-rendered[y,x]
        visible = end & (residual >= -.0035)
        count = int(visible.sum())
        hits = int((visible & (abs(residual) <= .003)).sum())
        if (visible & (residual > .006)).any():
            raise Rejected("projected can end conflicts with free space")
        result[name] = dict(visible=count, hits=hits, occluded=int(end.sum())-count)
    if sum(r["hits"] >= max(10, .8*r["visible"]) for r in result.values()) < 2:
        raise Rejected("insufficient independent can-end depth")
    return result


def track(before, frames, nominal, search, model, profile):
    previous = (np.r_[nominal[:,:2].mean(0),nominal[0,2]+.004], np.array([0.,0.,1.]))
    rows = []
    height = model.z[-1]
    if list(frames) not in ([5,10,20,40,60,80],[4,5,10,20,40,60,80,100]):
        raise Rejected("missing or reordered observations")
    for tick, views in frames.items():
        ref, current, _ = fixed_view_pairs(before, views)
        if len(current) < 2:
            raise Rejected("insufficient fixed views")
        points, _, _ = points_and_pixels(current, search, previous=ref)
        depth = [DepthView.measured(z,k,np.linalg.inv(cam)) for z,_,k,cam in current.values()]
        try:
            _, _, fit = estimate(points, model, [v[3][:3,3] for v in current.values()], views=depth)
            candidates = [fit]
        except AmbiguousFit as exc:
            candidates = exc.hypotheses
        if tick == 5 and 4 in frames:
            confirmed = []
            for candidate in candidates:
                try:
                    end = verify_far_end(current, candidate, profile)
                except Rejected:
                    continue
                if sum(v["hits"] >= max(10,.8*v["visible"]) for v in end.values()) >= 3:
                    confirmed.append(dict(candidate,early_end_audit=end))
            candidates = confirmed
        origin, axis, row = associate(previous, candidates, height)
        if tick in list(frames)[-4:] and (np.linalg.norm(origin-previous[0]) > .003 or axis @ previous[1] < .999):
            raise Rejected("can not stationary")
        previous = origin, axis
        rows.append(dict(tick=tick, candidate_count=len(candidates), fit=row))
    end = origin+axis*height
    inside = bool(np.all((np.minimum(origin,end)>=search[0]) & (np.maximum(origin,end)<=search[1])))
    return dict(status="axis_tracked_offline", frames=rows, end_m=end.tolist(),
                end_depth=verify_far_end(current, row, profile),
                axis_inside_search=inside, commands=0)
