"""Compound hulls for the shelf's lathed bottles. Simulation variant only."""
import numpy as np


def checked_counts(physical, planned):
    if len(physical)!=108 or physical.keys()!=planned.keys():
        raise ValueError("incomplete full-shelf planning inventory")
    for key,count in physical.items():
        if count<2 or planned[key]!=(count,count):
            raise ValueError(("incomplete compound in planner",key,count,planned[key]))
    return sum(physical.values())


def check_planner(env,world):
    from sapien.physx import PhysxRigidDynamicComponent
    from dsynth.planning.utils import get_fcl_object_name
    physical,planned={},{}
    for actor in env.actors["products"].values():
        key=get_fcl_object_name(actor)
        body=actor._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
        physical[key]=len(body.collision_shapes)
        item=world.get_object(key)
        if item is not None:
            planned[key]=(len(item.shapes),len(item.shape_poses))
    return checked_counts(physical,planned)


def split_rings(vertices):
    v=np.asarray(vertices,float).copy()
    heights,idx=np.unique(np.round(v[:,2],6),return_inverse=True)
    if len(heights)<4 or not np.isfinite(v).all():
        raise ValueError("missing profile")
    radii=np.asarray([np.linalg.norm(v[idx==i,:2],axis=1).max() for i in range(len(heights))])
    if not (0<heights[1]-heights[0]<.0017 and radii[1]>.5*max(radii)):
        raise ValueError("unreviewed foot")
    # Keep the flat support ring and cut only where the radius is locally
    # smaller than the chord between its adjacent rings.
    v[idx==1,2]=heights[0]
    heights[1]=heights[0]
    cuts=[0]
    for j in range(2,len(heights)-1):
        t=(heights[j]-heights[j-1])/(heights[j+1]-heights[j-1])
        gap=(1-t)*radii[j-1]+t*radii[j+1]-radii[j]
        if gap>.00005 and min(heights[j]-heights[cuts[-1]],heights[-1]-heights[j])>.002:
            cuts.append(j)
    cuts.append(len(heights)-1)
    return [v[(idx>=a)&(idx<=b)] for a,b in zip(cuts,cuts[1:])]


SECTIONS={
    "MonsterEnergyDrink":("monster_energy_drink_rotated.glb",(5,172)),
    "LitEnergyDrinkClassic":("lit_energy_-_energy_drink_by_mikhail_litvin_rotated.glb",(4,170)),
    "FantaSaborNaranja2L":("fanta_naranja_2l_rotated.glb",(10,80,221,280)),
    "GenericRedWineBottle":("GenericRedWineBottle.glb",(240,277)),
    "DuffBeerCan":("duff_can_rotated.glb",(4,114)),
}


def measured_duff_ring(vertices,floor):
    from scipy.spatial import ConvexHull
    v=np.asarray(vertices,float)
    z=v[:,2].min()
    ring=v[v[:,2]<=z+1e-6,:2]
    if len(ring)<64 or abs(z-floor)>.0001:
        raise ValueError("missing measured can foot")
    hull=ConvexHull(ring)
    rim=ring[hull.vertices]
    if (len(rim)!=64 or -hull.equations[:,2].max()<.0268
            or np.linalg.norm(rim,axis=1).max()>.02695):
        raise ValueError("unexpected can rim geometry")
    return np.c_[rim,np.full(len(rim),floor)]


def section_mesh(mesh,cuts,reference,*,measured=False):
    import trimesh
    v=np.asarray(mesh.vertices)
    floor=reference[:,2].min()
    base=reference[reference[:,2]<=floor+1e-6]
    if len(base)<3:
        raise ValueError("missing flat support")
    start=floor+.0017
    prior=measured_duff_ring(v,floor) if measured else base
    if measured:
        start=floor+1e-6
    segments=[]
    for z in np.asarray(cuts)/1000:
        ring=trimesh.intersections.mesh_plane(mesh,[0,0,1],[0,0,z]).reshape(-1,3)
        if not z>start or len(ring)<3:
            raise ValueError("invalid section plane")
        segments.append(np.vstack([prior,v[(v[:,2]>start)&(v[:,2]<z)],ring]))
        start,prior=z,ring
    segments.append(np.vstack([prior,v[v[:,2]>start]]))
    return segments


def compound(body,source,reference,cuts=None):
    import trimesh
    from sapien import physx
    from bottle_base_probe import points,geometry
    src,=body.collision_shapes
    mesh=trimesh.load(source,force="scene").to_mesh()
    vertices=np.asarray(mesh.vertices)
    if not np.allclose([vertices.min(0),vertices.max(0)],
                       [reference.min(0),reference.max(0)],atol=.0009):
        raise ValueError(("asset frame mismatch",source))
    result=physx.PhysxRigidDynamicComponent()
    import os
    from pathlib import Path
    measured=(os.environ.get("CONTACT_DUFF_RIM")=="1" and Path(source).name==SECTIONS["DuffBeerCan"][0])
    segments=section_mesh(mesh,cuts,reference,measured=measured) if cuts else split_rings(vertices)
    for seg in segments:
        shape=physx.PhysxCollisionShapeConvexMesh(seg,np.ones(3),src.physical_material)
        shape.set_collision_groups(src.get_collision_groups())
        for attr in ("density","patch_radius","min_patch_radius","rest_offset","contact_offset"):
            getattr(shape,"set_"+attr)(getattr(src,attr))
        result.attach(shape)
    result.name=body.name
    result.set_mass(body.mass)
    result.set_cmass_local_pose(body.cmass_local_pose)
    result.set_inertia(body.inertia)
    parts=[points(s) for s in result.collision_shapes]
    actual=np.vstack(parts)
    g=geometry(actual)
    if (g["bottom_tilt_deg"]>.01 or min(g["bottom_width_mm"]["0.0001"])<500*min(np.ptp(vertices[:,:2],axis=0))
            or not np.allclose([actual.min(0),actual.max(0)],[vertices.min(0),vertices.max(0)],atol=.0005)):
        raise ValueError(("rejected compound support",source,g))
    return result,g,len(parts)
