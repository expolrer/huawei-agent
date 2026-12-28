"""Offline RGB-D neighbor diagnostic only. Positive estimated gaps do not authorize motion."""

from pathlib import Path
import json, sys, numpy as np
from full_shelf_visual_probe import package_asset
from recovery import Rejected
from fallen_transfer import read_views, supported_estimate
from radial_pose import RadialProfile
from lateral_neighbor_review import lateral_review


def column_gaps(xy, center, radii):
    """Include every possible center behind the observed front along the shelf depth."""
    delta=xy-center
    front=np.linalg.norm(delta,axis=1)-radii
    column=np.hypot(delta[:,0],np.minimum(delta[:,1],0.))-radii
    return float(front.min()),float(column.min())


def profile_gap(points, floor, neighbor, origin, axis, model):
    """Fit the upright neighbor before the fall, then sample the tipped surface against it."""
    from scipy.optimize import least_squares
    height=points[:,2]-floor
    keep=(height>0)&(height<neighbor.z[-1])
    if keep.sum()<30:
        return None
    xy=points[keep,:2]
    radii=np.interp(height[keep],neighbor.z,neighbor.radius)
    initial=[np.median(xy[:,0]),np.min(xy[:,1])+np.median(radii)]
    fit=least_squares(lambda c:np.linalg.norm(xy-c,axis=1)-radii,initial,
                      loss="soft_l1",f_scale=.001)
    if not fit.success or np.mean(abs(fit.fun)<.003)<.8:
        return None
    side=np.cross(axis,[0.,0.,1.])
    if abs(np.linalg.norm(axis)-1)>1e-5 or np.linalg.norm(side)<.5:
        return None
    side/=np.linalg.norm(side)
    basis=np.column_stack((side,np.cross(axis,side),axis))
    surface=origin+model.support_points(128)@basis.T
    z=surface[:,2]-floor
    inside=(z>=0)&(z<=neighbor.z[-1])
    if not inside.any():
        return None
    front,column=column_gaps(surface[inside,:2],fit.x,np.interp(z[inside],neighbor.z,neighbor.radius))
    return dict(gap_mm=round(column*1000,3),front_mm=round(front*1000,3),center=fit.x.tolist(),
                points=len(xy),inliers=int(np.sum(abs(fit.fun)<.003)))


def locate(root, t, assets, *, slots=None, diagnostic_profile=False):
    case = t["case"]
    name = {"cola": "CocaColaPETProxy", "lit": "LitEnergyDrinkClassic"}.get(case, case)
    src = root / (case + "_tip")
    model = RadialProfile.from_glb(package_asset(assets, name))

    def read(n):
        return read_views(src / (n + ".npz"), np.asarray(t["shelf_from_world"]))

    early = [read("early_%03d" % i) for i in range(1, 5)] + [read("disturbed_005")]
    before = read("upright")
    after = read("disturbed_100")
    nominal = np.array(t["nominal_box_shelf_m"])
    pred = supported_estimate(before, early, after, nominal, model)
    return inspect_column(before,after,nominal,model,pred,t["slot"],slots,assets,
                          diagnostic_profile=diagnostic_profile)


def verified_layout(published, nominal):
    from full_shelf_recovery_probe import checked
    from verified_shelf_variant import SHA
    records=json.loads(checked(published/"manifest.json",SHA["manifest.json"]))["placement_records"]
    rows=[r for r in records if r["row"]==1]
    slots={(r["level"],r["column"]):r["sku"] for r in rows}
    x=nominal[:,0].mean()
    matches=[(r["level"],r["column"],1) for r in rows
             if r["collision_min_m"][0]<=x<=r["collision_max_m"][0]
             and abs(r["collision_min_m"][2]-nominal[0,2]-.004)<.007]
    if len(matches)!=1 or len(rows)!=36 or len(slots)!=36:
        raise Rejected("cannot identify one front slot")
    return matches[0],slots


def edge_margins(model,origin,axis,cell,side):
    """Signed deck boundary distance, not distance to a post or a collision test."""
    if (side not in (-1,1) or not side*axis[0]>.5 or not np.isfinite(origin).all()
            or not abs(np.linalg.norm(axis)-1.)<=1e-5):
        raise Rejected("unverified edge direction")
    x=origin[0]+model.z*axis[0]
    radius=model.radius*np.sqrt(max(0.,1.-axis[0]**2))
    boundary=cell.x_max if side>0 else cell.x_min
    return float(np.min(side*(boundary-x)-radius))


def nonfloor_clearance(model,origin,axis,triangles,floor):
    """Conservative box-distance bound for each axial frustum and nonfloor face."""
    if (not np.isfinite(floor) or not np.isfinite(triangles).all()
            or not np.isfinite(origin).all() or not abs(np.linalg.norm(axis)-1.)<=1e-5
            or not np.all(np.diff(model.z)>0) or not np.all(model.radius>0)):
        raise Rejected("invalid shelf or product surface")
    faces=triangles[triangles[:,:,2].max(axis=1)>floor+1e-6]
    if not len(faces):
        raise Rejected("missing shelf obstacles")
    centers=origin+model.z[:,None]*axis
    ext=model.radius[:,None]*np.sqrt(np.clip(1-axis*axis,0,1))
    lo=np.minimum((centers-ext)[1:],(centers-ext)[:-1])
    hi=np.maximum((centers+ext)[1:],(centers+ext)[:-1])
    gap=np.maximum(0,np.maximum(faces.min(axis=1)[:,None,:]-hi,lo-faces.max(axis=1)[:,None,:]))
    return float(np.linalg.norm(gap,axis=2).min())


def edge_screen_only(review):
    edge=review.get("edge",{})
    votes=review.get("votes",[])
    return (review.get("warning")=="edge_check_post_and_rear"
            and edge.get("motion_authorized") is False and edge.get("status")=="rear_and_post_observed"
            and len(votes)>=2 and all(n==0 for n in votes)
            and review.get("neighbor_gap") is not None and review["neighbor_gap"]>4.
            and all(np.isfinite(edge.get(k,np.nan)) and edge[k]>4.
                    for k in ("deck_margin_mm","nonfloor_mm","rear_gap_mm")))


def edge_depth_review(views,nominal,model,proposal,slot,published):
    """Measure the newly exposed rear column, leaving post checks to the shelf sweep."""
    from full_shelf_recovery_probe import checked
    from verified_shelf_variant import SHA,WIDE_MESH_NAME
    import trimesh
    from shelf_arm_frames import cell_from_verified_shelf
    from full_shelf_visual_probe import points_and_pixels
    if slot[1] not in (1,12) or slot[2]!=1:
        raise Rejected("expected front edge slot")
    cell=cell_from_verified_shelf(published,nominal)
    origin,axis=np.asarray(proposal["origin_m"]),np.asarray(proposal["axis"])
    edge=edge_margins(model,origin,axis,cell,1 if slot[1]==12 else -1)
    records=json.loads(checked(published/"manifest.json",SHA["manifest.json"]))["placement_records"]
    column=sorted((r for r in records if (r["level"],r["column"])==tuple(slot[:2])),key=lambda r:r["row"])
    if [r["row"] for r in column]!=[1,2,3] or len({r["sku"] for r in column})!=1:
        raise Rejected("expected three matching packages")
    rear=column[1]
    box=np.array([rear["collision_min_m"],rear["collision_max_m"]],float)
    box[:,1]+=.003
    reference=box[:,:2].mean(axis=0)
    box[0,2]=origin[2]+max(0.,axis[2]*model.z[-1])+model.radius.max()+.005
    box[1,2]-=.006
    box[1,1]=reference[1]+.002
    box[0,1]-=.006
    result=dict(deck_margin_mm=round(1000*edge,3),status="rear_unresolved",views={},motion_authorized=False)
    path=published/"scene"/WIDE_MESH_NAME
    checked(path,SHA["scene/"+WIDE_MESH_NAME])
    triangles=trimesh.load(path,force="scene").to_mesh().triangles
    result["nonfloor_mm"]=round(1000*nonfloor_clearance(model,origin,axis,triangles,cell.floor),3)
    if (box[0,2]>=box[1,2] or not {"head","right_head"}<=views.keys()
            or not np.linalg.norm(views["head"][3][:3,3]-views["right_head"][3][:3,3])>.02):
        return result
    for name in ("head","right_head"):
        try:
            pts=points_and_pixels({name:views[name]},box)[0]
        except Rejected:
            return result
        fit=profile_gap(pts,nominal[0,2]+.004,model,origin,axis,model)
        result["views"][name]=fit
        if not fit or not np.linalg.norm(reference-fit["center"])<=.003:
            return result
    left,right=result["views"].values()
    if not np.linalg.norm(np.subtract(left["center"],right["center"]))<=.0015:
        return result
    result["rear_gap_mm"]=min(left["gap_mm"],right["gap_mm"])
    if result["rear_gap_mm"]>4 and result["nonfloor_mm"]>4:
        result["status"]="rear_and_post_observed"
    return result


def inspect_column(before,after,nominal,model,proposal,slot,slots,assets,*,diagnostic_profile=False):
    pred=dict(proposal)
    from full_shelf_visual_probe import points_and_pixels

    p = np.asarray(pred["origin_m"])
    axis = np.asarray(pred["axis"])
    box = nominal.copy()
    box[0, 0] -= 0.45
    box[1, 0] += 0.45
    box[0, 2] += 0.012
    box[1, 2] = box[0, 2] + 0.12
    points = points_and_pixels(before, box)[0]
    points = points[
        (points[:, 0] < nominal[0, 0] - 0.01) | (points[:, 0] > nominal[1, 0] + 0.01)
    ]
    h = (points - p) @ axis
    r = np.linalg.norm(points - p - h[:, None] * axis, axis=1)
    gap = model.residual(np.column_stack([h, r]))
    inside = (h >= 0) & (h <= model.z[-1]) & (r < np.interp(h, model.z, model.radius))
    gap[inside] *= -1
    pred["neighbor_gap"] = round(float(gap.min() * 1000), 2) if len(gap) else None
    from full_shelf_visual_probe import fixed_view_pairs

    a, b, _ = fixed_view_pairs(before, after)
    box[1, 2] = box[0, 2] + 0.32
    votes = []
    for cam, view in a.items():
        try:
            pts, _, pixels = points_and_pixels({cam: view}, box)
        except Rejected:
            continue
        xx = (pts[:, 0] - nominal[:, 0].mean()) * np.sign(axis[0])
        region = (xx > 0.075) & (xx < model.z[-1] + 0.15)
        yy, xxp = np.array([(y, x) for _, y, x in pixels]).T
        delta = b[cam][0][yy, xxp] - view[0][yy, xxp]
        votes.append(int(np.sum(region & (delta > 0.008) & (b[cam][0][yy, xxp] > 0))))
    pred["votes"] = votes
    from scipy.optimize import least_squares

    side = np.sign(axis[0])
    xx = (points[:, 0] - nominal[:, 0].mean()) * side
    near = (
        (xx > 0.075)
        & (xx < 0.30)
        & (points[:, 1] < nominal[:, 1].mean() + 0.005)
        & (points[:, 2] < box[0, 2] + 0.075)
    )
    xy = points[near, :2]
    pred["gap"] = None
    if len(xy) >= 30:

        def residual(v):
            return np.linalg.norm(xy - v[:2], axis=1) - v[2]

        fit = least_squares(
            residual,
            [np.median(xy[:, 0]), np.min(xy[:, 1]) + 0.035, 0.035],
            loss="soft_l1",
            f_scale=0.001,
        )
        x, y, rad = fit.x
        if 0.015 < rad < 0.075 and np.mean(abs(fit.fun) < 0.003) > 0.8:
            hh = np.linspace(0, model.z[-1], 401)
            centers = p[:2] + hh[:, None] * axis[:2]
            radius = np.interp(hh, model.z, model.radius)
            normal = np.array([-axis[1], axis[0]])
            cross = (centers - [x, y]) @ normal
            closest = centers - np.clip(cross, -radius, radius)[:, None] * normal
            pred["gap"] = round(
                float((np.linalg.norm(closest - [x, y], axis=1).min() - rad) * 1000), 2
            )
    pred["warning"] = lateral_review(slot[1], 12, axis[0], pred["gap"], votes)
    if slots is not None and (pred["warning"]=="no_lateral_warning" or
                              (diagnostic_profile and pred["warning"]=="gap_unresolved")):
        level,column,_=slot
        adjacent=slots[(level,column+int(side))]
        neighbor=RadialProfile.from_glb(package_asset(assets,adjacent))
        fit=profile_gap(points[near],nominal[0,2]+.004,neighbor,p,axis,model)
        pred.update(adjacent=adjacent,profile=fit)
        if pred["warning"]=="no_lateral_warning" and (fit is None or not fit["gap_mm"]>4.):
            pred["warning"]="neighbor_profile_unresolved"
    return pred


def review(root, t, assets, *, slots=None):
    try:
        pred = locate(root, t, assets, slots=slots)
        error = None
    except Rejected as exc:
        pred = None
        error = str(exc)
    # Only use physical observations after fitting.
    src = root / (t["case"] + "_tip")
    key = t["neighbor_audit"]["target"]
    hits = []
    last = 0
    logs = ("disturbance_contacts", "surface_contacts")
    if "--snapshot-only" in sys.argv[3:]:
        logs = ()
    for log in logs:
        data = json.loads((src / (log + ".json")).read_text())
        for hit in data["hits"]:
            if any(x.endswith(key) for x in hit["pair"]):
                hits.append(hit["last"])
        last = max(last, data["steps"])
    sample = t["samples"][-1]
    assert sample["tick"] == 100
    actual = np.asarray(sample["target_root_shelf_m"])
    diff = (
        round(float(np.linalg.norm(pred["origin_m"] - actual) * 1000), 2)
        if pred
        else None
    )
    snapshot = src / "before_motion_contacts.json"
    touching = None
    if snapshot.exists():
        current = json.loads(snapshot.read_text())
        touching = any(any(x.endswith(key) for x in hit["pair"]) for hit in current["hits"])
    other = [
        i["after_disturbance"]["tilt_to_gravity_deg"]
        for i in t["neighbor_audit"]["items"]
        if i["name"] != key
    ]
    return dict(
        case=t["case"],
        last_hit=max(hits, default=0) if logs else None,
        trace_steps=last if logs else None,
        physical_touch_before_motion=touching,
        height_mm=round(1000 * (actual[2] - t["nominal_box_shelf_m"][0][2]), 2),
        tilt_deg=round(sample["tilt_deg"], 2),
        observed_neighbor_max_deg=round(max(other), 2),
        origin_error_mm=diff,
        rejection=error,
        change_pixels=pred["votes"] if pred else None,
        visible_gap_mm=pred["neighbor_gap"] if pred else None,
        lateral_review=pred["warning"] if pred else "target_unresolved",
        side_fit_gap_mm=pred["gap"] if pred else None,
        column_profile=pred.get("profile") if pred else None,
        motion_authorized=False,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]) / "vision"
    rows = json.loads((root / "full_shelf_visual_readback.json").read_text())["trials"]
    assert len(rows) == len({r["case"] for r in rows}) == 36
    aliases={"cola":"CocaColaPETProxy","lit":"LitEnergyDrinkClassic"}
    slots={tuple(t["slot"][:2]):aliases.get(t["case"],t["case"]) for t in rows}
    if set(slots)!={(level,col) for level in (2,3,4) for col in range(1,13)}:
        raise ValueError("expected the full three-level shelf layout")
    for t in rows:
        print(json.dumps(review(root, t, Path(sys.argv[2]),slots=slots)), flush=True)
