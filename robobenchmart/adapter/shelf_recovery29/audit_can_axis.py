"""Offline multi-frame visual pose diagnostic. No robot commands."""
import json
from pathlib import Path

import numpy as np
import trimesh

from audit_search_extent import read_views
from early_fall_direction import early_direction
from full_shelf_visual_probe import detect
from radial_pose import AmbiguousFit, DepthView, RadialProfile, estimate
from recovery import Rejected


class Meridian(RadialProfile):
    """Exact distance to segments for a rotational mesh with few distinct rings."""
    @classmethod
    def from_rings(cls, mesh):
        z = mesh.vertices[:, 2]
        rings = np.unique(z)
        r = np.linalg.norm(mesh.vertices[:, :2], axis=1)
        if not 3 <= len(rings) <= 32:
            raise ValueError("not a sparse ring profile")
        radius = np.array([r[z == h].max() for h in rings])
        if np.max(abs(np.interp(z, rings, radius)-r)) > 1e-6:
            raise ValueError("nonuniform ring")
        return cls(rings-rings[0], radius)

    def residual(self, lengths):
        # Include both end disks, and project onto the sloped rim rather than
        # comparing radii at a fixed height near an almost horizontal cap.
        path = np.column_stack((np.r_[0., self.z, self.z[-1]], np.r_[0., self.radius, 0.]))
        d = np.diff(path, axis=0)
        p = lengths[:, None, :] - path[:-1]
        t = np.einsum("ijk,jk->ij", p, d) / np.sum(d*d, axis=1)
        delta = p - t.clip(0, 1)[:, :, None]*d
        return np.sqrt(np.einsum("ijk,ijk->ij", delta, delta).min(axis=1))

    def support_points(self, radial_samples=24):
        z = np.unique(np.r_[self.z, np.linspace(0, self.z[-1], 65)])
        return RadialProfile(z, np.interp(z, self.z, self.radius)).support_points(radial_samples)


FRAMES = ("early_001", "early_002", "early_003", "early_004", "disturbed_005",
          "disturbed_010", "disturbed_020", "disturbed_040", "disturbed_060",
          "disturbed_080", "disturbed_100")


def bridge_depth(before, after, nominal, search, *, canonical=False):
    """Offline only: require two changed patches joined by measured front-slot pixels."""
    from full_shelf_visual_probe import fixed_view_pairs, points_and_pixels
    from recovery import cluster_indices, color_signature, color_ranked_component
    from scipy.spatial import cKDTree
    ref,current,_=fixed_view_pairs(before,after)
    _,rgb,_=points_and_pixels(ref,nominal)
    signature=color_signature(rgb)
    xyz,colors,ids=points_and_pixels(current,search,previous=ref)
    groups=cluster_indices(xyz)
    if len(groups)!=2:
        raise Rejected("expected two changed patches")
    for g in groups:
        if np.sqrt(color_signature(colors[g])*signature).sum()<.74:
            raise Rejected("different patch color")
    bridge=nominal.copy()
    bridge[1,1]=nominal[:,1].mean()
    pts,extra,keys=points_and_pixels(current,bridge)
    seen=set(ids)
    gap=[i for i,key in enumerate(keys) if key not in seen]
    if not gap:
        raise Rejected("missing bridge")
    full=np.vstack((xyz,pts[gap]))
    ids.extend(keys[i] for i in gap)
    merged_colors=np.vstack((colors,extra[gap]))
    if canonical:
        # Keep the same voxel representative when a pixel moves between the two sets.
        order=sorted(range(len(ids)),key=ids.__getitem__)
        ids=[ids[i] for i in order]
        full,merged_colors=full[order],merged_colors[order]
    picked,_=color_ranked_component(full,merged_colors,signature)
    if picked is None or any(cKDTree(picked).query(xyz[g])[0].max()>.007 for g in groups):
        raise Rejected("disconnected patches")
    return [ids[i] for i in cKDTree(full).query(picked)[1]],picked


def track(before, frames, nominal, search, model, *, frontal=False, bridge=False, canonical=False):
    if tuple(frames) != FRAMES:
        raise Rejected("missing or reordered observation")
    sign = early_direction(before, [frames[k] for k in FRAMES[:2]], nominal)["direction"]
    if not sign:
        raise Rejected("no early motion witness")
    box = search.copy()
    box[:, 0] += np.array([-1, 1])*model.z[-1]
    axis = np.array([0., 0., 1.])
    for views in frames.values():
        info, pixels, xyz = detect(before, views, nominal, box,priority_box=search if canonical else None)
        if bridge and info["status"]=="no_unique_color_component":
            pixels,xyz=bridge_depth(before,views,nominal,box,canonical=canonical)
        if len(pixels) < 65 or len(set(k for k, _, _ in pixels)) < 2:
            raise Rejected("lost candidate")
        centered = xyz-xyz.mean(0)
        if frontal:
            # Use the shelf plane only for the temporal sign; fit all 3D points below.
            centered[:, 1] = 0
        _, w, basis = np.linalg.svd(centered, full_matrices=False)
        current = basis[0]*np.sign(axis @ basis[0])
        if w[0] < 1.35*w[1] or current @ axis < np.cos(np.deg2rad(45)):
            raise Rejected("unstable axis")
        axis = current
    info, original, _ = detect(before, views, nominal, search,priority_box=search if canonical else None)
    if bridge and info["status"]=="no_unique_color_component":
        original,_=bridge_depth(before,views,nominal,search,canonical=canonical)
    if not original or not set(original).issubset(pixels) or axis[0]*sign < .9:
        raise Rejected("identity or direction mismatch")
    depth = [DepthView.measured(z, k, np.linalg.inv(p)) for z, _, k, p in views.values()]
    centers = [p[:3, 3] for _, _, _, p in views.values()]
    try:
        _, _, fit = estimate(xyz, model, centers, views=depth)
        hypotheses = [fit]
    except AmbiguousFit as exc:
        hypotheses = exc.hypotheses
    candidates = []
    for h in hypotheses:
        if not h["views"] or any(v["conflict_rate"] > .16 for v in h["views"]):
            continue
        if np.dot(axis, h["upright"]) >= .96:
            candidates.append(h)
    if not candidates:
        raise Rejected("no supported orientation")
    best = min(candidates, key=lambda h: h["error_m"]+max(v["front_residual_m"] for v in h["views"]))
    for h in candidates:
        if np.dot(best["upright"], h["upright"]) < .96 or np.linalg.norm(
                np.subtract(best["origin_m"], h["origin_m"])) > .013:
            raise Rejected("multiple compatible poses")
    return best, xyz


def audit(job, sku):
    mesh = trimesh.load(job.parents[2]/"shelf_recovery_assets_v01/shelf/scene/bottles"/(sku+".glb"), force="mesh")
    model = Meridian.from_rings(mesh)
    for i in range(5):
        d = job/f"fixture_{i}/vision"
        trials = json.loads((d/"full_shelf_visual_readback.json").read_bytes())["trials"]
        t, = [t for t in trials if t["case"] == sku]
        def read(k):
            return read_views(d/(sku+"_tip")/(k+".npz"), np.asarray(t["shelf_from_world"]))
        frames = {k:read(k) for k in FRAMES}
        before = read("upright")
        for invalid in (dict(list(frames.items())[1:]), dict(reversed(frames.items())),
                        dict.fromkeys(FRAMES, before), dict(zip(FRAMES, reversed(frames.values())))):
            try:
                track(before, invalid, np.array(t["nominal_box_shelf_m"]), np.array(t["search_box_shelf_m"]), model)
            except Rejected:
                continue
            raise AssertionError("invalid frame sequence accepted")
        try:
            fit, xyz = track(before, frames,
                             np.array(t["nominal_box_shelf_m"]), np.array(t["search_box_shelf_m"]), model)
        except Rejected as exc:
            print(i, str(exc))
            continue
        ref = np.array(t["fixture_audit_only"]["settled"])
        err = np.linalg.norm(ref[:3, 3]-fit["origin_m"])*1000
        deg = np.degrees(np.arccos(np.clip(ref[:3, 2] @ fit["upright"]/np.linalg.norm(ref[:3, 2]), -1, 1)))
        local = (xyz-ref[:3, 3]) @ ref[:3, :3]
        surface = model.residual(np.column_stack((local[:, 2], np.linalg.norm(local[:, :2], axis=1))))
        print(i, len(xyz), np.round([err, deg, 1000*max(surface)], 4))


if __name__ == "__main__":
    audit(Path.cwd(), "TonicWaterCan")
