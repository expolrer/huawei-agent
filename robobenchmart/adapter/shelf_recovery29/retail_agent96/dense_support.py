"""Refine the support search for a third delivery, using the active basket geometry."""
from itertools import product
import numpy as np
from staging_support import covers_footprint

def dense_floor(checker, coarse, base_in_slot, radius):
    from grasp_visibility import shape_mesh
    label='fixed_station_basket_guard'
    fixed,=[obj for name,obj in checker.scene.obstacles if name==label]
    local=np.linalg.inv(checker.scene.plan_from_slot)
    base=np.linalg.inv(base_in_slot)
    faces=[]
    for shape,relative in zip(fixed.shapes,fixed.shape_poses):
        mesh=shape_mesh(shape.get_collision_geometry())
        mesh.apply_transform(local @ (fixed.pose*relative).to_transformation_matrix())
        for tri,normal,area in zip(mesh.triangles,mesh.face_normals,mesh.area_faces):
            if normal[2]>.985 and np.ptp(tri[:,2])<.001 and area>1e-7:
                faces.append((tri,round(float(tri[:,2].mean()),3)))
    choices=[]
    pitch=.0025
    for surface in coarse['surfaces']:
        h=surface['z_m']
        triangles=np.array([tri[:,:2] for tri,height in faces if h==height])
        lo,hi=surface['xy_bounds_m']
        for x,y in product(*(np.arange(a+.010,b-.009,pitch) for a,b in zip(lo,hi))):
            pose=np.eye(4)
            pose[:3,3]=[x,y,h+.0025]
            xy=(base@pose)[:2,3]
            if np.linalg.norm(xy-[.374,.187])<.096 or np.linalg.norm(xy-[.318,.298])<.090:
                continue
            if not covers_footprint(triangles,[x,y],radius) or checker.scene.contacts(pose):
                continue
            pose[2,3]-=.0035
            hits=checker.scene.contacts(pose)
            if not hits or any(t['obstacle']!=label or t['depth_m'] is None or t['depth_m']>.002 for t in hits):
                continue
            choices.append(dict(xyz_slot_m=[x,y,h+.0025],support=label,floor_slot_z_m=h,
                                base_xy_m=xy.tolist()))
    return dict(coarse=coarse, pitch=pitch, footprint_m=radius, candidates=choices,
                status='basket_support_found' if choices else 'basket_support_rejected')
