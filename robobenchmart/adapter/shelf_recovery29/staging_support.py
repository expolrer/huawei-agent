"""Find an unchanged level shelf surface for an upright regrasp preview."""

from itertools import product

import numpy as np


def covers_footprint(triangles, xy, radius):
    """Test the disk interior and rim against the union of top triangles."""
    angles = np.linspace(0.,2*np.pi,32,endpoint=False)
    rim = np.column_stack((np.cos(angles),np.sin(angles)))
    points = np.r_[np.zeros((1,2)), .8*radius*rim, radius*rim]+np.asarray(xy)
    a,b,c = np.asarray(triangles,dtype=float).transpose(1,0,2)
    u,v = b-a,c-a
    denom = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    keep = np.abs(denom)>1e-10
    if not keep.any():
        return False
    a,u,v,denom = a[keep],u[keep],v[keep],denom[keep]
    d = points[:,None,:]-a
    s = (d[:,:,0]*v[:,1]-d[:,:,1]*v[:,0])/denom
    t = (u[:,0]*d[:,:,1]-u[:,1]*d[:,:,0])/denom
    return bool(np.all(np.any((s>=-1e-8)&(t>=-1e-8)&(s+t<=1.+1e-8),axis=1)))


def stationary_support_plane_groups(scene):
    from grasp_visibility import shape_mesh
    from recovery import Rejected

    groups = []
    in_slot = np.linalg.inv(scene.plan_from_slot)
    for name, obstacle in scene.obstacles:
        if not any(k in name for k in ("mixed_shelf", "feed_level_dock")):
            continue
        by_height = {}
        for shape, relative in zip(obstacle.shapes, obstacle.shape_poses):
            try:
                mesh = shape_mesh(shape.get_collision_geometry())
            except Rejected:
                continue
            world = in_slot @ (obstacle.pose*relative).to_transformation_matrix()
            mesh.apply_transform(world)
            for tri, normal in zip(mesh.triangles, mesh.face_normals):
                if normal[2]<.98 or np.ptp(tri[:,2])>.001:
                    continue
                h = float(np.mean(tri[:,2]))
                if -.04<=h<=.08:
                    by_height.setdefault(round(h,3),[]).append(tri[:,:2])
        groups.extend((name,h,np.asarray(tris)) for h,tris in by_height.items() if tris)
    return groups


def staging_clearance_sites(scene, model, home_xy, *, limit=16):
    """Bounded static candidates only; physical support and withdrawal remain separate."""
    home = np.asarray(home_xy,dtype=float)
    radius = float(model.radius[0])+.002
    candidates = []
    surface = []
    for name,z,tri in stationary_support_plane_groups(scene):
        report = dict(support=name,z=float(z),triangles=len(tri),covered=0,clear=0)
        surface.append(report)
        for off in product(np.arange(-.18,.181,.018),np.arange(-.126,.127,.018)):
            if not .039<=np.linalg.norm(off)<=.20:
                continue
            xy = home + off
            if not covers_footprint(tri,xy,radius):
                continue
            report["covered"] += 1
            hover = np.eye(4)
            hover[:3,3] = [*xy,z+.0025]
            if scene.contacts(hover):
                continue
            resting = hover.copy()
            resting[2,3] -= .0035
            contacts = scene.contacts(resting)
            if not contacts or any(c["obstacle"]!=name or c["depth_m"] is None or c["depth_m"]>.002 for c in contacts):
                continue
            report["clear"] += 1
            candidates.append(dict(support=name,xyz_slot_m=hover[:3,3].tolist(),offset_from_original_m=list(off)))
    candidates.sort(key=lambda r:np.linalg.norm(r["offset_from_original_m"]))
    return dict(status="staging_footprints_found" if candidates else "no_staging_footprint",
                surfaces=surface,total_candidates=len(candidates),candidates=candidates[:limit],motion_authorized=False)
