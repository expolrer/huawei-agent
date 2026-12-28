"""Offline check of a registered grip's upright return using archived local collision hulls."""
import json
import numpy as np


def rear_room(vertices, center, rear_center, tilt_deg=.25):
    """Conservative gap to an upright second item at arbitrary yaw, at fixed base XY."""
    v=np.asarray(vertices,float)
    xy=np.asarray(center,float)
    rear=np.asarray(rear_center,float)
    if (v.ndim!=2 or v.shape[1]!=3 or len(v)<4 or not np.isfinite(v).all()
            or xy.shape!=(2,) or rear.shape!=(2,) or not np.isfinite([xy,rear]).all()
            or rear[1]<=xy[1] or not 0<=tilt_deg<=5):
        raise ValueError("invalid return envelope")
    radius=np.linalg.norm(v[:,:2],axis=1)
    reach=np.max(radius+abs(v[:,2])*np.sin(np.radians(tilt_deg)))
    return float((rear[1]-xy[1]-radius.max()-reach)*1000)


def depth_candidates(gap_mm):
    """Rank outward shifts by symmetric tolerance to seating error, with 1 mm rear reserve."""
    if not np.isfinite(gap_mm):
        raise ValueError("invalid measured gap")
    choices=[]
    for outward in range(10):
        rear=gap_mm+outward
        tolerance=min(10-outward,rear-1)
        if tolerance>=1:
            choices.append(dict(outward_mm=outward,rear_mm=rear,tolerance_mm=tolerance))
    return sorted(choices,key=lambda row:(-row["tolerance_mm"],row["outward_mm"]))


def screen_depth(mesh,pose,front,deck,gap_mm):
    from wine_landing29 import release_floor_gate, Rejected
    for candidate in depth_candidates(gap_mm):
        trial=pose.copy()
        margins=[]
        try:
            for scale in (-1,0,1):
                trial[1,3]=pose[1,3]+(scale*candidate["tolerance_mm"]-candidate["outward_mm"])/1000
                support=release_floor_gate(trial,mesh,front,deck)
                margins.append(min(support["com_margin_m"])*1000)
        except Rejected:
            continue
        return dict(candidate,min_sampled_support_mm=min(margins),motion_authorized=False)
    return None


def review_slot(roots,sku,vision):
    import trimesh
    from wine_landing29 import release_floor_gate
    if len(roots)!=2 or roots[0].resolve()==roots[1].resolve() or vision["sku"]!=sku:
        raise ValueError("two independent archives and matched visual estimate required")
    views=[]
    for root in roots:
        def read(name):
            return json.loads((root/name).read_bytes())
        d=read("full_shelf_visual_readback.json")
        trial,=[t for t in d["trials"] if t["case"]==sku]
        slot=[int(vision[k]) for k in ("level","column","row")]
        if d["loaded_product_actors"]!=108 or trial["slot"]!=slot or slot[2]!=1:
            raise ValueError("unmatched shelf station")
        item=read(sku+"_tip/posthoc_geometry.json")
        label=item["target"].split("]_",1)[1]
        if label.split(":")[0].split(".")[-1]!=sku or not label.endswith(":0"):
            raise ValueError("unexpected hull")
        graph=json.loads(next((root/"scene").glob("pick*json")).read_bytes())["graph"]
        pos={name:np.asarray(data["matrix"])[:2,3] for parent,name,data in graph if parent=="world"}
        rows=read("row_gap3.json")["rows"]
        if len(pos)!=108 or len(rows)!=108:
            raise ValueError("not a full shelf")
        rear=label[:-1]+"1"
        shift=np.asarray(rows["[ENV#0]_"+rear]["shift_mm"])
        if not np.allclose(shift,[0,3,0],atol=.003,rtol=0):
            raise ValueError("unexpected second-row shift")
        box=np.asarray(trial["nominal_box_shelf_m"])
        if not np.allclose(pos[label],box.mean(axis=0)[:2],atol=.0005,rtol=0):
            raise ValueError("front center mismatch")
        deck=box[0,2]+.004
        shelf=trimesh.load(root/"scene/shelf_metal_lateral_gap2.glb",force="mesh")
        mask=(shelf.face_normals[:,2]>.99)&(shelf.area_faces>.10)&(abs(shelf.triangles[:,:,2].mean(1)-deck)<.003)
        front=float(shelf.triangles[mask,:,1].min())
        views.append((d["aligned_stations_sha256"],np.vstack(item["parts"]),box,pos[rear]+shift[:2]/1000,front))
    if not all(np.array_equal(x,y) for x,y in zip(*views)):
        raise ValueError("archives disagree on geometry")
    _,v,box,rear,front=views[0]
    mesh=trimesh.convex.convex_hull(v)
    xy=box.mean(axis=0)[:2]+np.array([float(vision[k+"_minus_nominal_mm"]) for k in "xy"])/1000
    pose=np.eye(4)
    pose[:2,3]=xy
    pose[2,3]=deck-v[:,2].min()
    support=release_floor_gate(pose,mesh,front,deck)
    return dict(sku=sku,nominal_support_mm=min(support["com_margin_m"])*1000,
                depth=screen_depth(mesh,pose,front,deck,rear_room(v,xy,rear)),
                yaw_gap_mm=rear_room(v,xy,rear,0),tilt_gap_mm=rear_room(v,xy,rear),
                motion_authorized=False)
