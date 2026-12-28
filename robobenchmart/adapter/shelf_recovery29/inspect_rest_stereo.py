"""Replay held-object depth checks on archived synthetic rest trials only."""
import hashlib
import json
from pathlib import Path

import numpy as np


def axial_score(depth, renders):
    """Compare the same wrist rays at every angle, split by checkerboard."""
    z = np.asarray(depth)
    stack = np.asarray(renders)
    if stack.shape != (31, *z.shape) or z.ndim != 2:
        raise ValueError("invalid axial depth stack")
    mask = (z > .08) & np.isfinite(stack).all(0) & (abs(np.median(stack,0)-z-.0005)<.003)
    y,x = np.where(mask)
    err = np.minimum(abs(stack[:,y,x]-z[y,x]-.0005)*1000,3.)
    votes = []
    for parity in (0,1):
        part = err[:,(x+y)%2 == parity]
        if part.shape[1] < 120:
            raise ValueError("insufficient shared wrist rays")
        scores = (np.sqrt(part**2+.4**2)-.4).mean(1)
        i,j = np.argsort(scores)[:2]
        if scores[j]-scores[i] <= 1e-9:
            raise ValueError("indistinguishable wrist rotations")
        votes.append(dict(angle=int(i)-15, rays=part.shape[1], gap_mm=float(scores[j]-scores[i])))
    if votes[0]["angle"] != votes[1]["angle"]:
        raise ValueError("inconsistent wrist rotations")
    return votes


def review_axial(live,pose,mesh,colors,pooled):
    """Offline fit using the visual mesh only, with the original three-view gates."""
    from scipy.spatial.transform import Rotation
    import full_shelf_temporal_track as track
    from recovery import Rejected
    mesh = track.SingleSidedVisual(mesh)
    evidence = dict(motion_authorized=False)
    audit = {}
    try:
        fit = track.contact_triangulation(live,pose,mesh,colors,audit,pooled=pooled)
    except Rejected as exc:
        evidence["front_only_reason"] = str(exc)
        if str(exc) != "insufficient visible bottle surface" or "pose" not in audit.get("fit",{}):
            raise
        base = np.array(audit["fit"]["pose"])
        model = track.ring_profile(mesh,mean_facets=True)
        z,_,k,cam = live["wrist"]
        def rotated(angle):
            mat = base.copy()
            mat[:3,:3] = base[:3,:3] @ Rotation.from_euler("z",angle,degrees=True).as_matrix()
            return mat
        renders = [track.radial_depth(model,rotated(a),z.shape,k,cam) for a in range(-15,16)]
        votes = axial_score(z,renders)
        evidence["votes"] = votes
        audit = {}
        fit = track.contact_triangulation(live,rotated(votes[0]["angle"]),mesh,colors,audit,pooled=pooled)
    evidence.update(status=fit["status"],tilt_deg=fit["tilt_deg"],pose=fit["pose"],
                    counts={c:audit[c] for c in ("head","right_head","wrist")})
    return evidence


def verify_detail(base, detail):
    for key,n,scale in (("head",256,1),("right_head",256,2),("wrist",128,2)):
        z,rgb,k,cam = base[key]
        high,color,intrinsics,pose = detail[key]
        shift = (scale-1)/2
        expected = np.array([[scale,0,shift],[0,scale,shift],[0,0,1]]) @ k
        if (z.shape != (n,n) or high.shape != (n*scale,n*scale)
                or rgb.shape != z.shape+(3,) or color.shape != high.shape+(3,)
                or not np.allclose(intrinsics,expected,rtol=0,atol=.001)
                or not np.allclose(pose,cam,rtol=0,atol=1e-6)):
            raise ValueError("mismatched detail view: "+key)
    if not np.array_equal(base["head"][0],detail["head"][0]):
        raise ValueError("different head depth frame")


def inspect(path, project, *, review_spin=False, detail=False):
    import trimesh
    from recovery import Rejected
    from inspect_rest_hover import inspect_hover
    from review_fallen_neighbors import verified_layout
    from short_bottle_upright_audit import read_views
    from full_shelf_visual_probe import package_asset
    from full_shelf_temporal_track import (prepare_landing_depth, contact_triangulation,
                                            ring_profile, radial_depth)
    from radial_pose import RadialProfile
    from fallen_transfer import side_depth_profile, centered_side_estimate, entry_pixels

    raw = path.read_bytes()
    doc = json.loads(raw)
    report = inspect_hover(doc)
    report.update(motion_authorized=False, receipt_sha256=hashlib.sha256(raw).hexdigest(),
                  visual_result="not_checked")
    if report["errors"]:
        return report
    trial, = doc["trials"]
    active = trial["active_view"]
    box = np.array(trial["nominal_box_shelf_m"])
    published = project/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    slot, catalog = verified_layout(published,box)
    sku = catalog[slot[:2]]
    aliases = {"lit":"LitEnergyDrinkClassic", "cola":"CocaColaPETProxy"}
    case = trial["case"]
    if tuple(trial["slot"]) != slot or aliases.get(case,case) != sku:
        raise ValueError("incorrect station or item")
    source = package_asset(project/"shelf_recovery_assets_v01",sku)
    model = RadialProfile.from_glb(source)
    mesh = trimesh.load(source,force="mesh")
    report.update(sku=sku, depth_method=prepare_landing_depth(mesh,model))
    profile = side_depth_profile(mesh,model)
    def view(name):
        return read_views(path.parent/(case+"_tip")/(name+".npz"),np.array(trial["shelf_from_world"]))

    before,ref,live = (view(name) for name in ("upright","disturbed_100","recipe_return_hover"))
    report["detail"] = detail
    if detail:
        high = view("recipe_hover_detail")
        verify_detail(live,high)
        live = high
    pose = np.array(active["return_preview"]["hover"]["pose"])
    projected = ring_profile(mesh,mean_facets=True)
    report["visible"] = {}
    for key in ("head","right_head","wrist"):
        z,_,k,cam = live[key]
        expected = radial_depth(projected,pose,z.shape,k,cam)
        mask = np.isfinite(expected) & np.isfinite(z) & (z>.08)
        report["visible"][key] = int(np.sum(mask & (abs(z+.0005-expected)<.003)))
    audit = {}
    try:
        proposal,points = centered_side_estimate(before,ref,box,profile,with_points=True)
        _,pixels = entry_pixels(before,ref,profile,proposal,points)
        colors = np.array([ref[c][1][y,x] for c,y,x in pixels])
        report["reference_pixels"] = len(colors)
        fit = contact_triangulation(live,pose,mesh,colors,audit,pooled=bool(active.get("compound_transfer")))
        report.update(visual_result=fit["status"],tilt_deg=fit["tilt_deg"],pose=fit["pose"])
    except Rejected as exc:
        report.update(visual_result="rejected",visual_reason=str(exc))
    if review_spin and report.get("visual_reason") == "insufficient visible bottle surface" and report["depth_method"] == "native_mesh" and "reference_pixels" in report:
        try:
            report["offline_axial"] = review_axial(live,pose,mesh,colors,bool(active.get("compound_transfer")))
        except (Rejected,ValueError) as exc:
            report["offline_axial"] = dict(status="rejected",reason=str(exc),motion_authorized=False)
    report["height_counts"] = {k:audit[k] for k in ("head","right_head","wrist") if k in audit}
    return report


if __name__ == "__main__":
    import sys
    print(json.dumps(inspect(Path(sys.argv[1]),Path(sys.argv[2]),review_spin="--review-spin" in sys.argv[3:],
                             detail="--detail" in sys.argv[3:]),allow_nan=False))
