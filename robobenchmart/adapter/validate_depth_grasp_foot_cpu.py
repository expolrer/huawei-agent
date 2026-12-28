"""Compare contact stability on a static plane without a robot or renderer."""

import argparse
import json
from pathlib import Path

import numpy as np
import sapien
import trimesh
from transforms3d.quaternions import axangle2quat,qmult

from depth_grasp_contract import save_json
from depth_grasp_support_geometry import flatten_proxy_foot,same_mass_properties,upright_angles


def physical_body(entity):
    return entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)


def simulate(path, rows, vertical_offset, mass, tilt_deg, *, stock_contact_offset=None, timestep=.01,
             stock_solver_position=None, stock_solver_velocity=None):
    scene=sapien.Scene([sapien.physx.PhysxCpuSystem()])
    scene.set_timestep(timestep)
    builder=scene.create_actor_builder()
    builder.set_initial_pose(sapien.Pose(p=[0.,0.,-.05]))
    builder.add_box_collision(half_size=[2.,2.,.05])
    builder.build_static(name="floor")
    actors=[]
    for j,row in enumerate(rows):
        p=(np.asarray(row["collision_min_m"])+row["collision_max_m"])*.5
        p[2]=.001+vertical_offset
        q=qmult(axangle2quat([0.,0.,1.],np.deg2rad(row["loaded_yaw_deg"])),
                axangle2quat([1.,0.,0.],np.deg2rad(tilt_deg)))
        builder=scene.create_actor_builder()
        builder.add_convex_collision_from_file(str(path))
        builder.set_initial_pose(sapien.Pose(p=p,q=q))
        entity=builder.build(name=f"row_{j+1}")
        body=physical_body(entity)
        if stock_solver_position is not None:
            body.set_solver_position_iterations(stock_solver_position)
            if body.get_solver_position_iterations()!=stock_solver_position:
                raise ValueError("Could not bind stock position iteration count")
        if stock_solver_velocity is not None:
            body.set_solver_velocity_iterations(stock_solver_velocity)
            if body.get_solver_velocity_iterations()!=stock_solver_velocity:
                raise ValueError("Could not bind stock velocity iteration count")
        if stock_contact_offset is not None:
            for shape in body.collision_shapes:
                if shape.get_rest_offset()!=0.:
                    raise ValueError("Unexpected stock rest offset; preserve geometry")
                shape.set_contact_offset(stock_contact_offset)
        if mass is not None:
            m,i,com=mass[j]
            body.set_mass(m)
            body.set_inertia(i)
            body.set_cmass_local_pose(com)
        actors.append(entity)

    original_mass=[(body.get_mass(),np.asarray(body.get_inertia()).copy(),body.get_cmass_local_pose())
                   for body in (physical_body(a) for a in actors)]
    if mass is not None:
        for a,b in zip(mass,original_mass):
            x=(a[0],a[1],a[2].p,a[2].q)
            y=(b[0],b[1],b[2].p,b[2].q)
            if not same_mass_properties(x,y):
                raise ValueError(f"Bottle support changed mass properties: {x} vs {y}")
    origin=np.asarray([actor.pose.p for actor in actors])
    _,yaw_origin=upright_angles([a.pose.q for a in actors])
    angle_peaks=np.zeros(len(actors))
    xy_peaks=angle_peaks.copy()
    yaw_peaks=angle_peaks.copy()
    inter_stock_impulse=0.
    for _ in range(round(6./timestep)):
        scene.step()
        angle,yaw=upright_angles([actor.pose.q for actor in actors])
        delta_yaw=np.abs((yaw-yaw_origin+180.)%360.-180.)
        p=np.asarray([actor.pose.p for actor in actors])
        angle_peaks=np.maximum(angle_peaks,angle)
        yaw_peaks=np.maximum(yaw_peaks,delta_yaw)
        xy_peaks=np.maximum(xy_peaks,np.linalg.norm(p[:,:2]-origin[:,:2],axis=1))
        for contact in scene.get_contacts():
            if all(getattr(x,"entity",x).name.startswith("row_") for x in contact.bodies):
                inter_stock_impulse=max(inter_stock_impulse,max(
                    (float(np.linalg.norm(p.impulse)) for p in contact.points),default=0.))
    body=physical_body(actors[0])
    margin=body.collision_shapes[0].get_contact_offset()
    return dict(max_tilt_deg=angle_peaks.tolist(),final_tilt_deg=angle.tolist(),max_xy_m=xy_peaks.tolist(),
                max_yaw_change_deg=yaw_peaks.tolist(),max_inter_stock_impulse_ns=inter_stock_impulse,
                stock_solver_iterations=[body.get_solver_position_iterations(),body.get_solver_velocity_iterations()],
                stock_contact_offset_m=margin,timestep_s=timestep),original_mass


def main(scene_root,output,all_proxies=False,contact_probe=False,solver_probe=False):
    manifest=json.loads((scene_root/"manifest.json").read_text())
    skus=("CocaColaPETProxy","SpritePETProxy","PepsiPETProxy","SpringWater","MineralWater")
    if solver_probe and not all_proxies:
        skus=("CocaColaPETProxy","SpritePETProxy","PepsiPETProxy","SparklingLime","MineralWater")
    if all_proxies:
        skus=tuple(item["sku"] for level in manifest["levels"] for item in manifest["per_level_catalog"][str(level)]
                   if item["kind"]=="procedural_proxy")
        if len(set(skus))!=len(skus) or len(skus)!=manifest["procedural_skus"]:
            raise ValueError("Procedure-generated shelf roster changed")
    output.mkdir()
    records=[]
    for sku in skus:
        rows=sorted([r for r in manifest["placement_records"] if r["sku"]==sku],key=lambda r:r["row"])
        if [r["row"] for r in rows]!=[1,2,3]:
            raise ValueError("Unexpected authored bottle lane")
        original=scene_root/"scene"/"bottles"/(sku+".glb")
        mesh=trimesh.load(original,force="scene",process=False).to_geometry()
        points,info=flatten_proxy_foot(mesh.vertices)
        fixed=trimesh.Trimesh(vertices=points,faces=mesh.faces,process=False).convex_hull
        path=output/(sku+".obj")
        fixed.export(path)
        a,m=simulate(original,rows,-mesh.bounds[0,2],None,.15)
        b,_=simulate(path,rows,-mesh.bounds[0,2],m,.15)
        row=dict(sku=sku,geometry=info,authored_support=a,adjusted_support=b)
        if contact_probe:
            # Change one integration/contact parameter at a time, without changing rest offset or pose.
            reduced,_=simulate(path,rows,-mesh.bounds[0,2],m,.15,stock_contact_offset=.0005)
            shorter,_=simulate(path,rows,-mesh.bounds[0,2],m,.15,timestep=.002)
            row.update(flat_support_half_mm_contact_margin=reduced,flat_support_two_ms_timestep=shorter)
        if solver_probe:
            for label,mesh_path in (("authored",original),("flat",path)):
                for parameter,override in (("position_32",dict(stock_solver_position=32)),
                                           ("velocity_4",dict(stock_solver_velocity=4))):
                    row[f"{label}_{parameter}"],_=simulate(mesh_path,rows,-mesh.bounds[0,2],m,.15,**override)
        records.append(row)
        save_json(output/"summary.json",records)
        print(json.dumps(row),flush=True)
    save_json(output/"finished.json",dict(cases=len(records),steps=600,timestep_s=.01,initial_tilt_deg=.15,
        robot_present=False,renderer_present=False,original_scene_changed=False,all_proxies=all_proxies,
        contact_probe=contact_probe,solver_probe=solver_probe))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--all-proxies",action="store_true")
    p.add_argument("--contact-probe",action="store_true")
    p.add_argument("--solver-probe",action="store_true")
    main(**vars(p.parse_args()))
