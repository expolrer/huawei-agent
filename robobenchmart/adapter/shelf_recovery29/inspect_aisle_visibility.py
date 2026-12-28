"""Offline only: measure arm occlusion at fixed tool pose, never generate commands."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def transform(node):
    m = np.eye(4)
    if node is not None:
        m[:3, 3] = np.fromstring(node.get("xyz", "0 0 0"), sep=" ")
        angles = np.fromstring(node.get("rpy", "0 0 0"), sep=" ")
        m[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
    return m


def blocked(mesh, link, cam, k, x, y, depth):
    # Interpolate inverse depth to exclude triangles behind the target.
    world = mesh.vertices @ link[:3, :3].T + link[:3, 3]
    p = ((world - cam[:3, 3]) @ cam[:3, :3]) @ k.T
    if np.any(p[:, 2] <= 0):
        raise ValueError("link intersects camera near plane")
    uv = (p[:, :2] / p[:, 2:])[mesh.faces]
    mask = ((uv[:,:,0].max(1) >= x.min()) & (uv[:,:,0].min(1) <= x.max())
            & (uv[:,:,1].max(1) >= y.min()) & (uv[:,:,1].min(1) <= y.max()))
    a = uv[mask]
    b = np.roll(a, -1, axis=1) - a
    e = (x[:,None,None]-a[:,:,0])*b[:,:,1] - (y[:,None,None]-a[:,:,1])*b[:,:,0]
    inside = (e.min(2) >= 0) | (e.max(2) <= 0)
    inv = 1. / p[mesh.faces[mask], 2]
    area = e.sum(2)
    # Edge 1 -> 2 gives the weight of vertex 0, and so on.
    z_inv = (np.roll(e, -1, axis=2)*inv).sum(2) / np.where(abs(area)>1e-10, area, np.inf)
    return np.any(inside & (z_inv >= 1. / depth[:,None]), axis=1)


def readback_kinematics(urdf, station, trial):
    root = ET.parse(urdf)
    if station["trace_sha256"] != trial["station"]["trace_sha256"]:
        raise ValueError("station mismatch")
    base = np.eye(4)
    base[:3,3] = station["base_world_xyz"]
    base[:3,:3] = Rotation.from_quat(np.roll(station["base_world_quaternion_wxyz"], -1)).as_matrix()
    base = trial["shelf_from_world"] @ base
    arm = trial["station"]["arm_joints"]
    names = ["torso_lift_joint", *arm, "gripper_axis", "r_gripper_finger_joint", "l_gripper_finger_joint"]
    joints = [root.find(f'joint[@name="{n}"]') for n in names]
    limits = [j.find("limit") for j in joints[1:8]]
    bounds = np.array([[float(b.get("lower","-inf")),float(b.get("upper","inf"))] for b in limits]).T

    def fk(q, jaws):
        links = {"base_link":base}
        for j, value in zip(joints, [station["lift_m"], *q, 0, *jaws], strict=True):
            m = transform(j.find("origin"))
            if j.get("type") != "fixed":
                axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
                if j.get("type") == "prismatic":
                    m[:3,3] += m[:3,:3] @ axis * value
                else:
                    m[:3,:3] = m[:3,:3] @ Rotation.from_rotvec(axis*value).as_matrix()
            links[j.find("child").get("link")] = links[j.find("parent").get("link")] @ m
        return links

    return root, joints, bounds, fk


def arm_visuals(root,joints):
    import trimesh
    meshes = []
    for j in joints[1:]:
        name = j.find("child").get("link")
        for visual in root.findall(f'link[@name="{name}"]/visual'):
            asset = visual.find("geometry/mesh")
            mesh = trimesh.load(asset.get("filename"), force="mesh")
            mesh.apply_scale(np.fromstring(asset.get("scale","1 1 1"), sep=" "))
            mesh.apply_transform(transform(visual.find("origin")))
            meshes.append((name,mesh))
    if not meshes:
        raise ValueError("missing arm visuals")
    return meshes


def survey(urdf, station, trial, views, model, offsets):
    from full_shelf_temporal_track import radial_depth
    root, joints, bounds, fk = readback_kinematics(urdf, station, trial)
    view = trial["active_view"]
    q0 = np.array(view["return_trace"][-1]["measured_rad"])
    pose = np.array(view["return_preview"]["aisle"]["pose"])
    jaws = view["measured_jaws_m"]
    g = fk(q0, jaws)["gripper_link"]
    def err(q):
        a = fk(q, jaws)["gripper_link"]
        return np.r_[a[:3,3]-g[:3,3], Rotation.from_matrix(g[:3,:3].T @ a[:3,:3]).as_rotvec()]

    meshes = arm_visuals(root,joints)
    rays = {}
    for key in ("head","right_head"):
        z, _, k, cam = views[key]
        d = radial_depth(model,pose,z.shape,k,cam)
        y,x = np.where(np.isfinite(d))
        rays[key] = (cam,k,x,y,d[y,x])
    rows = []
    for off in offsets:
        fit = least_squares(lambda q:np.r_[err(q),q[2]-q0[2]-off],q0,bounds=bounds,gtol=1e-11)
        if not fit.success or np.max(abs(fit.fun)) > 1e-6:
            rows.append(dict(offset=off, status="unresolved"))
            continue
        row = dict(offset=off, status="projection_only", motion_authorized=False)
        # Test both jaw assignments because the readback may be in left-first order.
        for key, args in rays.items():
            counts = []
            for pair in (jaws, jaws[::-1]):
                frames = fk(fit.x, pair)
                hits = [blocked(mesh,frames[n],*args) for n,mesh in meshes]
                counts.append(int((~np.any(hits,axis=0)).sum()))
            row[key] = min(counts)
        rows.append(row)
    return rows
