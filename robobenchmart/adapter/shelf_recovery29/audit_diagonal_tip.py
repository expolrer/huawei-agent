"""Offline geometry only: screen ideal heel pivots against archived collision parts."""
import json
from pathlib import Path

import fcl
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def convex(vertices):
    m = trimesh.convex.convex_hull(vertices)
    faces = np.column_stack((np.full(len(m.faces), 3), m.faces))
    return fcl.Convex(np.asarray(m.vertices), len(faces), faces.astype(np.int32).ravel())


def inventory(root):
    trials = json.loads((root / "full_shelf_visual_readback.json").read_bytes())["trials"]
    shelf = trimesh.load(root / "scene/shelf_metal_lateral_gap2.glb", force="mesh")
    top = shelf.triangles[(shelf.face_normals[:, 2] > .99) &
                          (shelf.area_faces > .1) & (shelf.triangles_center[:, 2] > 1.35)]
    front = top[:, :, 1].min()
    parts = {}
    for t in trials:
        level, col, row = t["slot"]
        if level == 4:
            g = json.loads((root / (t["case"] + "_tip") / "posthoc_geometry.json").read_bytes())
            parts[col-1] = t["case"], g
    slots = {}
    for _, name, data in json.loads(next((root / "scene").glob("pick*.json")).read_bytes())["graph"]:
        level, col, row = map(int, name.split(":")[-3:])
        if level != 3:
            continue
        case, g = parts[col]
        assert g["target"].endswith(name.rsplit(":", 1)[0] + ":0")
        pose = np.array(data["matrix"], float)
        origin = pose[:3, 3].copy()
        origin[1] += .003 * row
        origin[2] = 0
        vs = [np.asarray(v) @ pose[:3, :3].T for v in g["parts"]]
        z = min(v[:, 2].min() for v in vs)
        for v in vs:
            v[:, 2] -= z
        slots[col, row] = case, origin, np.vstack(vs), [convex(v) for v in vs]
    assert len(slots) == 36
    return front, slots


def sweep(front, slots, col, sign, centered=False):
    case, origin, v, shapes = slots[col, 0]
    neighbors = [(key, fcl.CollisionObject(shape, fcl.Transform(pos)))
                 for key, (_, pos, _, models) in slots.items()
                 if key != (col, 0) for shape in models]
    free = []
    for yaw in range(1 if centered else 46):
        a = np.deg2rad(yaw)
        d = np.array([sign*np.cos(a), -np.sin(a), 0.])
        heel = (v[v[:, 2] < .001] @ d).max()
        for tilt in np.deg2rad(np.arange(0, 91, 2)):
            r = Rotation.from_rotvec(np.cross([0., 0., 1.], d)*tilt).as_matrix()
            pos = origin + heel*(1-np.cos(tilt))*d
            if centered:
                pos = origin - .5*v[:, 2].max()*np.sin(tilt)*d
            pos[2] = -(v @ r[2]).min()
            tf = fcl.Transform(r, pos)
            moving = [fcl.CollisionObject(shape, tf) for shape in shapes]
            hit = next((k for k, obj in neighbors for part in moving if fcl.collide(part, obj)), None)
            if hit is not None:
                break
        else:
            # Axis length above deck footprint, not a stability or COM test.
            span = v[:, 2].max() if yaw == 0 else min(v[:, 2].max(), (pos[1]-front)/-d[1])
            free.append((yaw, round(1000*span, 1)))
    print(case, sign, "center" if centered else "heel", len(free), free[:1], free[-1:])


if __name__ == "__main__":
    front, slots = inventory(Path("shapeFallSurvey29.I5ymGFX3/vision"))
    print("front", front)
    for col in (2, 5, 8):
        for sign in (-1, 1):
            sweep(front, slots, col, sign)
            sweep(front, slots, col, sign, centered=True)
