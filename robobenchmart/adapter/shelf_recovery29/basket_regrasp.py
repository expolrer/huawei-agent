"""Use the unchanged basket as a temporary supported regrasp site."""

from collections import defaultdict
from itertools import product

import numpy as np

from staging_support import covers_footprint


def basket_floor_candidates(checker, model, *, limit=8, footprint_radius_m=None):
    """Restore the fixed basket collision geometry if the arm-only model omits it."""
    from mplib.collision_detection.fcl import FCLObject
    from dsynth.planning.utils import SapienPlanningWorldV2
    from grasp_visibility import shape_mesh
    from recovery import Rejected

    fcl=checker.pp.robot.get_fcl_model()
    checker.pp.robot.set_qpos(checker.start,True)
    objects=dict(zip(fcl.get_collision_link_names(),fcl.get_collision_objects(),strict=True))
    original=objects.get("basket")
    links=[s for s in checker.b.agent.robot.get_links() if s.name=="basket"]
    if len(links)!=1 or len(links[0]._objs)!=1:
        raise Rejected("expected one physics basket on the locked base")
    link=links[0]
    actual=checker.planner.world_from_plan.inv().to_transformation_matrix() @ link.pose.sp.to_transformation_matrix()
    imported=original is None or not original.shapes
    if imported:
        original=SapienPlanningWorldV2.convert_physx_component(link._objs[0])
        if original is None:
            raise Rejected("the physics basket has no usable collision parts")
        pose=checker.planner.world_from_plan.inv()*original.pose
    else:
        pose=original.pose
    planned=pose.to_transformation_matrix()
    error=float(np.max(abs(actual-planned)))
    if error>.001:
        raise Rejected(f"basket planning and measured coordinates disagree by {error:.6f}")

    label="fixed_station_basket_guard"
    if any(n==label for n,_ in checker.scene.obstacles):
        raise Rejected("basket was already added to the payload screen")
    fixed=FCLObject(label,pose,original.shapes,original.shape_poses)
    if imported:
        checker.world.add_object(fixed)
    checker.scene.obstacles.append((label,fixed))
    local=np.linalg.inv(checker.scene.plan_from_slot)
    groups=defaultdict(list)
    all_xyz=[]
    for shape,relative in zip(fixed.shapes,fixed.shape_poses):
        mesh=shape_mesh(shape.get_collision_geometry())
        mesh.apply_transform(local @ (fixed.pose*relative).to_transformation_matrix())
        all_xyz.append(mesh.vertices)
        for tri,normal,area in zip(mesh.triangles,mesh.face_normals,mesh.area_faces):
            if normal[2]>.985 and np.ptp(tri[:,2])<.001 and area>1e-7:
                groups[round(float(tri[:,2].mean()),3)].append((tri,area))
    bounds=np.concatenate(all_xyz)
    rim=float(bounds[:,2].max())
    supported=[]
    surfaces=[]
    radius=float(model.radius[0])+.002 if footprint_radius_m is None else float(footprint_radius_m)
    if not np.isfinite(radius) or not .010<=radius<=.130:
        raise ValueError("invalid supported footprint radius")
    for h,faces in sorted(groups.items()):
        triangles=np.asarray([t for t,_ in faces])
        area=float(sum(a for _,a in faces))
        lo,hi=triangles.min(axis=(0,1)),triangles.max(axis=(0,1))
        if area<.008 or rim-h<.045:
            continue
        diag=dict(z_m=h,area_m2=area,xy_bounds_m=[lo[:2].tolist(),hi[:2].tolist()],covered=0,clear=0)
        surfaces.append(diag)
        for xy in product(*(np.arange(a+.010,b-.009,.014) for a,b in zip(lo[:2],hi[:2]))):
            if not covers_footprint(triangles[:,:,:2],xy,radius):
                continue
            diag["covered"]+=1
            point=np.eye(4)
            point[:3,3]=[*xy,h+.0025]
            if checker.scene.contacts(point):
                continue
            point[2,3]-=.0035
            touch=checker.scene.contacts(point)
            if not touch or any(t["obstacle"]!=label or t["depth_m"] is None or t["depth_m"]>.002 for t in touch):
                continue
            diag["clear"]+=1
            point[2,3]+=.0035
            supported.append(dict(xyz_slot_m=point[:3,3].tolist(),support=label,floor_slot_z_m=float(h),
                                  centered_distance_m=float(np.linalg.norm(np.asarray(xy)-(lo[:2]+hi[:2])/2.))))
    supported.sort(key=lambda r:r["centered_distance_m"])
    # Prefer separate parts of the floor, rather than adjacent samples of one IK target.
    choices=[]
    for row in supported:
        if all(np.linalg.norm(np.asarray(c["xyz_slot_m"])-row["xyz_slot_m"])>=.033 for c in choices):
            choices.append(row)
            if len(choices)>=limit:
                break
    return dict(status="basket_support_found" if choices else "basket_support_rejected",added_to_arm_world=imported,
                measured_plan_error=error,shape_count=len(fixed.shapes),rim_slot_z_m=rim,surfaces=surfaces,
                total_supported_samples=len(supported),candidates=choices,motion_authorized=False)


def basket_side_hover(scene, model, landing, heading_deg, roll_deg):
    """Screen an already horizontal cylinder; do not rely on it tipping after release."""
    from scipy.spatial.transform import Rotation

    if not np.isfinite([heading_deg,roll_deg]).all():
        raise ValueError("invalid basket side-rest angles")
    center_z=.5*float(model.z[-1])
    xy=np.asarray(landing["xyz_slot_m"],dtype=float)[:2]
    floor=float(landing["floor_slot_z_m"])
    orientation=(Rotation.from_euler("z",heading_deg,degrees=True)
                 *Rotation.from_euler("y",90.,degrees=True)
                 *Rotation.from_euler("z",roll_deg,degrees=True)).as_matrix()
    center=np.asarray([*xy,floor])
    footprint=model.support_points(64).copy()
    footprint[:,2]-=center_z
    low=float((footprint@orientation[2]).min())
    arm_pose=np.eye(4)
    arm_pose[:3,:3]=orientation
    arm_pose[:3,3]=center-orientation[:,2]*center_z+[0.,0.,-low]
    # Bracket physical catalog contact with the actual basket, not just its visual z estimate.
    lo,hi=-.002,.003
    def offset(z):
        pose=arm_pose.copy()
        pose[2,3]+=z
        return pose,scene.contacts(pose)
    _, under=offset(lo)
    _, over=offset(hi)
    if (not under or over or any(t["obstacle"]!=landing["support"] or t["depth_m"] is None
                                 or t["depth_m"]>.003 for t in under)):
        return dict(status="basket_side_contact_unresolved",under=under,over=over)
    for _ in range(10):
        mid=(hi+lo)/2
        _, hit=offset(mid)
        if any(t["obstacle"]!=landing["support"] for t in hit):
            return dict(status="basket_side_object_conflict",contacts=hit)
        if hit:
            lo=mid
        else:
            hi=mid
    hover, contacts=offset(hi+.002)
    if contacts:
        return dict(status="basket_side_hover_blocked",contacts=contacts)
    witness,_=offset(lo)
    return dict(status="basket_side_geometry_clear",payload_pose_slot=hover.tolist(),
                first_support_pose_slot=witness.tolist(),contact_bracket_m=[lo,hi],
                support_gap_m=.002,static_rest_verified=False)
