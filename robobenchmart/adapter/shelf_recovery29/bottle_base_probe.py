"""Isolated passive gravity test. No links to the controller or shelf are modified."""
from pathlib import Path

import numpy as np
import sapien
from sapien import physx
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh


def flat_variant(scene):
    """Only change the bottom ring in a private, freshly staged diagnostic scene."""
    import hashlib, json, struct, yaml
    scene=scene.resolve()
    path=scene/"bottles"/"YogurtDrinkBottle.glb"
    if path.resolve()!=path or path.stat().st_nlink!=1:
        raise ValueError("requires independent bottle asset")
    data=bytearray(path.read_bytes())
    original=hashlib.sha256(data).hexdigest()
    if original!="8120f578e228cc78e9d30209d4385db5d42644e2bb2e89d0bc6ecbeaa964bfbc":
        raise ValueError("different catalog bottle")
    length=struct.unpack_from("<I",data,12)[0]
    doc=json.loads(data[20:20+length])
    attr=doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
    acc=doc["accessors"][attr]
    view=doc["bufferViews"][acc["bufferView"]]
    offset=28+length+view.get("byteOffset",0)+acc.get("byteOffset",0)
    points=np.frombuffer(data,dtype="<f4",count=acc["count"]*3,offset=offset).reshape(-1,3)
    lower=(points[:,2]>0)&(points[:,2]<=.001)
    if not lower.any() or not np.allclose(np.linalg.norm(points[lower,:2],axis=1),.0252,atol=1e-6):
        raise ValueError("unexpected base profile")
    dz=float(points[lower,2].max())
    points[lower,2]=0.
    revised=scene/"bottles"/"YogurtDrinkBottle_flat_probe.glb"
    with revised.open("xb") as stream:
        stream.write(data)
    config=scene/"input_config.yaml"
    text=config.read_text()
    if path.name not in text:
        raise ValueError("catalog reference missing")
    def replace(x):
        if isinstance(x,dict):
            return {k:replace(v) for k,v in x.items()}
        if isinstance(x,list):
            return [replace(v) for v in x]
        if isinstance(x,str) and Path(x).name==path.name:
            return str(revised)
        return x
    config.write_text(yaml.safe_dump(replace(yaml.safe_load(text)),sort_keys=False))
    return dict(original=original,variant=hashlib.sha256(data).hexdigest(),changed=int(lower.sum()),dz_m=dz)


def points(s):
    t=s.local_pose.to_transformation_matrix()
    return (np.asarray(s.vertices)*s.scale) @ t[:3,:3].T+t[:3,3]


def geometry(v):
    z=v[:,2]-v[:,2].min()
    normals=np.unique(np.round(-ConvexHull(v).equations[:,:3],6),axis=0)
    angles=np.rad2deg(np.arccos(np.clip(normals[:,2],-1,1)))
    return dict(count=len(v), minimum_z=float(v[:,2].min()), bottom_tilt_deg=float(angles.min()),
                bottom_width_mm={str(m):(1000*np.ptp(v[z<=m/1000,:2],axis=0)).tolist()
                                 for m in [.0001,.1,.5,1.]})


def inventory(env):
    rows = []
    for name,actor in env.unwrapped.actors["products"].items():
        body=actor._objs[0].find_component_by_type(physx.PhysxRigidDynamicComponent)
        row=dict(name=str(name),actor=actor._objs[0].name)
        rows.append(row)
        shapes=body.collision_shapes if body else []
        if not shapes or not all(isinstance(s,physx.PhysxCollisionShapeConvexMesh) for s in shapes):
            row["unsupported"]=[type(s).__name__ for s in shapes]
            continue
        row.update(geometry(np.vstack([points(s) for s in shapes])))
    return rows


def study(hold,target,root):
    source=target._objs[0].find_component_by_type(physx.PhysxRigidDynamicComponent)
    shapes=source.collision_shapes
    v=np.vstack([points(s) for s in shapes])
    asset=Path(root)/"shelf_recovery_assets_v01/shelf/scene/bottles/YogurtDrinkBottle.glb"
    visible=np.asarray(trimesh.load(asset,force="scene").to_mesh().vertices)
    data=dict(visual=geometry(visible),physics=geometry(v),shape_count=len(shapes),mass=float(source.mass),
              dt=float(1/hold.env.unwrapped.sim_freq),cases={})
    data["inventory"]=inventory(hold.env)
    for mode in ("original","flat_support","flush_mesh"):
        rows=[]
        for theta in (0.,.5,-.5,1.,-1.,2.,-2.):
            scene=sapien.Scene()
            scene.set_timestep(data["dt"])
            floor=scene.create_actor_builder()
            floor.add_box_collision(half_size=[.5,.5,.01])
            floor.set_initial_pose(sapien.Pose([0,0,-.01]))
            floor.build_static(name="floor")
            entity=sapien.Entity()
            body=physx.PhysxRigidDynamicComponent()
            bottom=visible[visible[:,2]<=visible[:,2].min()+.001]
            radius=float(np.linalg.norm(bottom[:,:2],axis=1).max())
            if not .024<radius<.026:
                raise ValueError("unrecognized catalog bottom ring")
            for s in shapes:
                if mode=="flush_mesh":
                    geom=points(s).copy()
                    geom[geom[:,2]<geom[:,2].min()+.001,2]=geom[:,2].min()
                    dup=physx.PhysxCollisionShapeConvexMesh(geom,np.ones(3),s.physical_material)
                else:
                    dup=physx.PhysxCollisionShapeConvexMesh(s.vertices,s.scale,s.physical_material)
                    dup.set_local_pose(s.local_pose)
                dup.set_contact_offset(s.contact_offset)
                dup.set_rest_offset(s.rest_offset)
                body.attach(dup)
            if mode=="flat_support":
                angles=np.arange(24)*(2*np.pi/24)
                ring=radius*np.stack([np.cos(angles),np.sin(angles)],axis=1)
                pad=np.vstack([np.c_[ring,np.full(len(ring),v[:,2].min()+dz)] for dz in (0.,.002)])
                support=physx.PhysxCollisionShapeConvexMesh(pad,np.ones(3),shapes[0].physical_material)
                body.attach(support)
                data["radius_m"]=radius
            p=np.vstack([points(s) for s in body.collision_shapes])
            data[mode+"_tilt"]=geometry(p)["bottom_tilt_deg"]
            if mode=="original":
                assert np.max(np.min(np.linalg.norm(v[:,None]-p[None,:],axis=2),axis=1))<1e-6
            rot=Rotation.from_euler("x",theta,degrees=True)
            entity.add_component(body)
            entity.set_pose(sapien.Pose([0,0,.0002-rot.apply(p)[:,2].min()],rot.as_quat()[[3,0,1,2]]))
            scene.add_entity(entity)
            body.set_mass(source.mass)
            body.set_inertia(source.inertia)
            body.set_cmass_local_pose(source.cmass_local_pose)
            body.set_linear_damping(source.linear_damping)
            body.set_angular_damping(source.angular_damping)
            body.set_solver_position_iterations(source.get_solver_position_iterations())
            body.set_solver_velocity_iterations(source.get_solver_velocity_iterations())
            body.set_sleep_threshold(source.sleep_threshold)
            history=[]
            for _ in range(400):
                scene.step()
                R=entity.pose.to_transformation_matrix()
                history.append(float(np.rad2deg(np.arctan2(np.linalg.norm(R[:2,2]),R[2,2]))))
            rows.append(dict(initial=theta,final=history[-1],peak=max(history),last100_range=np.ptp(history[-100:]).item(),
                             tilt_deg=history))
        data["cases"][mode]=rows
    return data
