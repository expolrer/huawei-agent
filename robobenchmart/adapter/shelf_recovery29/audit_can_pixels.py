"""Score archived detections by independent shelf and stock ray intersections."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import trimesh

from audit_can_axis import FRAMES, Meridian, track
from audit_search_extent import read_views
from audit_shape_falls import inspect_trial
from full_shelf_visual_probe import detect, package_asset


@lru_cache(maxsize=40)
def load_mesh(path):
    return trimesh.load(path, force="scene").to_mesh()


def first_depth(mesh, pose, origin, rays, depth):
    # Rays have camera z=1, so the intersection parameter is optical depth.
    o = np.linalg.solve(pose[:3, :3], origin-pose[:3, 3])
    v = np.linalg.solve(pose[:3, :3], rays.T).T
    lo = np.minimum(o, o+v*(depth+.003)[:, None])
    hi = np.maximum(o, o+v*(depth+.003)[:, None])
    rows = np.flatnonzero(((hi >= mesh.bounds[0]) & (lo <= mesh.bounds[1])).all(axis=1))
    z = np.full(len(depth), np.inf)
    if len(rows):
        points, ids, _ = mesh.ray.intersects_location(
            np.tile(o, (len(rows), 1)), v[rows], multiple_hits=False)
        if len(ids):
            d = v[rows[ids]]
            z[rows[ids]] = np.sum((points-o)*d, axis=1)/np.sum(d*d, axis=1)
    return z


def score(folder, assets, views, pixels, actor):
    truth = json.loads((folder/"posthoc_geometry.json").read_bytes())
    if actor != truth["target"] or len(truth["poses"]) != 108:
        raise ValueError("identity mismatch")
    shelf = load_mesh(folder.parent/"scene/shelf_metal_lateral_gap2.glb")
    results = []
    for key, (depth, _, k, camera) in views.items():
        selected = [(y,x) for name,y,x in pixels if name == key]
        if not selected:
            continue
        y,x = np.array(selected).T
        observed = depth[y,x]
        rays = (camera[:3,:3] @ np.linalg.solve(k, np.vstack([x,y,np.ones_like(x)]))).T
        origin = camera[:3,3]
        other = first_depth(shelf, np.eye(4), origin, rays, observed)
        for name, pose in truth["poses"].items():
            sku = name.split(":")[0].split(".")[-1]
            z = first_depth(load_mesh(package_asset(assets,sku)), np.array(pose), origin, rays, observed)
            if name == actor:
                target = z
            else:
                other = np.minimum(other, z)
        err = abs(observed-target)
        valid = (err <= .002) & (target+.002 < other)
        results.append((key, len(y), int(valid.sum()), round(float(err.max()*1000), 3)))
    return results


def exclude_shelf(views, shelf, box):
    for z, _, k, camera in views.values():
        y, x = np.nonzero(z > .08)
        rays = (camera[:3,:3] @ np.linalg.solve(k, np.vstack([x,y,np.ones_like(x)]))).T
        origin = camera[:3,3]
        xyz = origin+rays*z[y,x,None]
        keep = np.all((xyz >= box[0]) & (xyz <= box[1]), axis=1)
        measured = z[y[keep],x[keep]]
        blocked = first_depth(shelf, np.eye(4), origin, rays[keep], measured) <= measured+.002
        z[y[keep][blocked],x[keep][blocked]] = 0.


def archived_scene(folder,assets,actor):
    archive=json.loads((folder/"posthoc_geometry.json").read_bytes())
    assert actor==archive["target"] and len(archive["poses"])==108
    obstacles=trimesh.collision.CollisionManager()
    obstacles.add_object("shelf",load_mesh(folder.parent/"scene/shelf_metal_lateral_gap2.glb"))
    for name,pose in archive["poses"].items():
        if name!=actor:
            sku=name.split(":")[0].split(".")[-1]
            obstacles.add_object(name,load_mesh(package_asset(assets,sku)),transform=np.array(pose))
    # Check for early target contact separately from shelf clearance.
    for i,part in enumerate(archive["parts"]):
        obstacles.add_object(f"target-{i}",trimesh.convex.convex_hull(np.asarray(part)),
                             transform=np.array(archive["poses"][actor]))
    return archive,obstacles


def clearance(folder,assets,actor,fit,xyz,model):
    from audit_can_pads import compare_pads
    _,obstacles=archived_scene(folder,assets,actor)
    return {(a,t):compare_pads(folder,fit,xyz,model,obstacles=obstacles,angle=a,travel=t)
            for a in (65,75,85) for t in (0.,.045,.115)}


def run(job, *, filter_shelf=False, pads=False, sweep_hand=False, reach_check=False, transfer=False, setback=.022, shape_tilt=False, only=None, lift=False, rise_mm=30,bridge=False):
    if lift and not shape_tilt:
        raise ValueError("lift requires shape tilt")
    base = job.parent if job.name.startswith("fixture_") else job
    assets = base.parents[2]/"shelf_recovery_assets_v01"
    if shape_tilt and not (transfer and filter_shelf and setback==.022):
        raise ValueError("shape tilt requires shelf-filtered 22mm transfer")
    vision = job/"vision"
    doc = json.loads((vision/"full_shelf_visual_readback.json").read_bytes())
    for t in doc["trials"]:
        sku = t["case"]
        if only is not None and sku!=only:
            continue
        if not sku.endswith("Can") or sku=="DuffBeerCan":
            continue
        status=inspect_trial(t,vision)
        if status!="clear":
            print(job.name,sku,"excluded",status,flush=True)
            continue
        folder = vision/(sku+"_tip")
        def read(name):
            return read_views(folder/(name+".npz"),np.array(t["shelf_from_world"]))
        model = Meridian.from_rings(load_mesh(package_asset(assets,sku)))
        before = read("upright")
        frames = {k:read(k) for k in FRAMES}
        nominal = np.array(t["nominal_box_shelf_m"])
        box = np.array(t["search_box_shelf_m"])
        if filter_shelf:
            # Preserve the reference depth for subtraction. Filter current observations only.
            region = box.copy()
            region[:,0] += np.array([-1,1])*model.z[-1]
            shelf = load_mesh(vision/"scene/shelf_metal_lateral_gap2.glb")
            for views in frames.values():
                exclude_shelf(views, shelf, region)
        fit, xyz = track(before,frames,nominal,box,model,frontal=True,bridge=bridge)
        box[:,0] += np.array([-1,1])*model.z[-1]
        after = frames[FRAMES[-1]]
        info, pixels, cloud = detect(before,after,nominal,box)
        if bridge and info['status']=='no_unique_color_component':
            from audit_can_axis import bridge_depth
            pixels,cloud=bridge_depth(before,after,nominal,box)
        np.testing.assert_array_equal(xyz,cloud)
        if len(set(pixels)) != len(cloud):
            raise ValueError("duplicate pixel")
        if pads=="closure":
            from audit_can_pads import compare_pads
            half=float(model.z[-1]/2)
            results=compare_pads(folder,fit,xyz,model,offset=-min(.026,max(0.,half-.038)),
                                 tilt=0. if half<.055 else -8.,closure=True)
        elif transfer:
            from audit_can_arm import evaluate_arm
            results=evaluate_arm(folder,assets,t,fit,xyz,model,fine=True,transfer=True,setback=setback,shape_tilt=shape_tilt,lift=lift,rise_mm=rise_mm)
        elif reach_check:
            from audit_can_reach import reach
            results=[(a,reach(folder,t,fit,xyz,model,a,reverse=True)) for a in (40,45,50,55,60,65,75,92)]
        elif sweep_hand:
            results=clearance(folder,assets,t["neighbor_audit"]["target"],fit,xyz,model)
        elif pads:
            from audit_can_pads import compare_pads
            results = compare_pads(folder,fit,xyz,model)
        else:
            results = score(folder,assets,after,pixels,t["neighbor_audit"]["target"])
        truth = json.loads((folder/"posthoc_geometry.json").read_bytes())
        pose = np.array(truth["poses"][truth["target"]])
        err = np.linalg.norm(pose[:3,3]-fit["origin_m"])*1000
        axis = pose[:3,2]/np.linalg.norm(pose[:3,2])
        angle = np.degrees(np.arccos(np.clip(axis @ fit["upright"],-1,1)))
        print(job.name,sku,round(float(err),4),round(float(angle),4),results,flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter-shelf", action="store_true")
    parser.add_argument("--pads", action="store_true")
    parser.add_argument("--sweep-hand", action="store_true")
    parser.add_argument("--reach-check", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--shape-tilt", action="store_true")
    parser.add_argument("--lift", action="store_true")
    parser.add_argument("--shift-inward", action="store_true")
    parser.add_argument("--exit-check", action="store_true")
    parser.add_argument("--setback-mm", type=int, choices=[20,21,22], default=22)
    parser.add_argument("jobs", nargs="+")
    args = parser.parse_args()
    for path in args.jobs:
        run(Path(path).resolve(), filter_shelf=args.filter_shelf, pads=args.pads,
            sweep_hand=args.sweep_hand, reach_check=args.reach_check, transfer=args.transfer, setback=args.setback_mm*.001,
            shape_tilt=args.shape_tilt,lift="exit" if args.exit_check else "inward" if args.shift_inward else args.lift)
