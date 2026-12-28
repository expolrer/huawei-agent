"""Offline audit of link geometry inside the shelf, using only recorded joint states."""
import json
from pathlib import Path
import numpy as np


def clipped_margin(vertices, edges, cell):
    """Linear clearance extrema occur at retained vertices or cut edges."""
    if not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("invalid collision hull")
    inside = vertices[:,1]>=cell.front
    depth = float(vertices[:,1].max()-cell.front)
    if not inside.any():
        return dict(depth_mm=depth*1000)
    crosses = inside[edges[:,0]] != inside[edges[:,1]]
    a,b = vertices[edges[crosses]].transpose(1,0,2)
    cut = a+(b-a)*((cell.front-a[:,1])/(b[:,1]-a[:,1]))[:,None]
    retained = np.vstack((vertices[inside],cut))
    face,gap = min((cell.clearance(p) for p in retained),key=lambda pair:pair[1])
    return dict(depth_mm=depth*1000,margin_mm=gap*1000,face=face)


def link_hulls(root,joints):
    import trimesh
    from inspect_aisle_visibility import transform
    for joint in joints[1:]:
        name = joint.find("child").get("link")
        geometries = root.findall(f'link[@name="{name}"]/collision')
        if not geometries:
            raise ValueError("missing link collision "+name)
        for geometry in geometries:
            asset = geometry.find("geometry/mesh")
            if asset is None:
                raise ValueError("unsupported link shape")
            mesh = trimesh.load(asset.get("filename"),force="mesh")
            mesh.apply_scale(np.fromstring(asset.get("scale","1 1 1"),sep=" "))
            mesh.apply_transform(transform(geometry.find("origin")))
            hull = mesh.convex_hull
            yield name,np.asarray(hull.vertices),np.asarray(hull.edges_unique)


def jaw_envelope(root,joints,fk):
    from scipy.spatial import ConvexHull
    zero = np.zeros(7)
    fingers = {}
    for i,joint in enumerate(joints[-2:]):
        if joint.get("type")!="prismatic":
            raise ValueError("non-prismatic finger")
        limit = joint.find("limit")
        low,high = float(limit.get("lower")),float(limit.get("upper"))
        if not 0<=low<high<=.05:
            raise ValueError("invalid finger travel")
        name = joint.find("child").get("link")
        base = fk(zero,[0,0])[name]
        fingers[name] = [np.linalg.solve(base,fk(zero,np.eye(2)[i]*d)[name]) for d in (low,high)]
    for name,vertices,edges in link_hulls(root,joints):
        if name in fingers:
            cloud = np.vstack([vertices@m[:3,:3].T+m[:3,3] for m in fingers[name]])
            faces = ConvexHull(cloud).simplices
            edges = np.vstack([faces[:,[i,(i+1)%3]] for i in range(3)])
            vertices = cloud
        yield name,vertices,edges


def review(folder,project,stations,*,all_steps=False):
    from inspect_aisle_visibility import readback_kinematics
    from inspect_rest_hover import inspect_hover
    from shelf_arm_frames import cell_from_verified_shelf
    doc = json.loads((folder/"full_shelf_visual_readback.json").read_bytes())
    if inspect_hover(doc)["errors"]:
        raise ValueError("unverified hover")
    trial, = doc["trials"]
    station, = [s for s in json.loads(stations.read_bytes())["poses"] if s["case"]==trial["case"]]
    if [station["level"],station["column"],1]!=trial["slot"]:
        raise ValueError("wrong station")
    root,joints,_,fk = readback_kinematics(folder/"fetch_basket_lift800.urdf",station["profile"],trial)
    published = project/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    cell = cell_from_verified_shelf(published,np.asarray(trial["nominal_box_shelf_m"]))
    view = trial["active_view"]
    jaws = view["return_preview"]["hover"]["measured_jaws_m"]
    result = {}
    hulls = list(jaw_envelope(root,joints,fk) if all_steps else link_hulls(root,joints))
    trace = view["return_trace"]
    for index in (range(len(trace)) if all_steps else [len(trace)-1]):
        for key in ("measured_rad","commanded_rad"):
            if all_steps:
                jaws = [0.,0.]
            for pair in ((jaws,) if all_steps else (jaws,jaws[::-1])):
                frames = fk(trace[index][key],pair)
                for name,vertices,edges in hulls:
                    frame = frames[name]
                    row = clipped_margin(vertices@frame[:3,:3].T+frame[:3,3],edges,cell)
                    item = result.setdefault(name,dict(depth_mm=row["depth_mm"]))
                    item["depth_mm"] = max(item["depth_mm"],row["depth_mm"])
                    if row.get("margin_mm",np.inf)<item.get("margin_mm",np.inf):
                        item.update(margin_mm=row["margin_mm"],face=row["face"],source=key,step=index+1)
    return dict(motion_authorized=False,slot=trial["slot"],links=result,all_steps=all_steps)


if __name__=="__main__":
    import sys
    print(json.dumps(review(*(Path(x) for x in sys.argv[1:4]),all_steps="--all" in sys.argv[4:]),allow_nan=False))
