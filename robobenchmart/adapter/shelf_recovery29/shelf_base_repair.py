"""Full-shelf collision-only base correction and passive acceptance."""
import json
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from sapien import physx
from mani_skill.utils.building.actor_builder import ActorBuilder
from bottle_base_probe import points, geometry, inventory


def corrected(body, v):
    src, = body.collision_shapes
    floor = v[:, 2].min()
    xyz = v.copy()
    low = xyz[:, 2] <= floor + .0017
    xyz[low, 2] = floor
    shape = physx.PhysxCollisionShapeConvexMesh(xyz, np.ones(3), src.physical_material)
    shape.set_collision_groups(src.get_collision_groups())
    for attr in ('density', 'patch_radius', 'min_patch_radius', 'rest_offset', 'contact_offset'):
        getattr(shape, 'set_'+attr)(getattr(src, attr))
    result = physx.PhysxRigidDynamicComponent()
    result.attach(shape)
    result.name = body.name
    result.set_mass(body.mass)
    result.set_cmass_local_pose(body.cmass_local_pose)
    result.set_inertia(body.inertia)
    actual = points(shape)
    g = geometry(actual)
    if (g['bottom_tilt_deg'] > .01 or min(g['bottom_width_mm']['0.0001']) < .5*min(np.ptp(v[:,:2],axis=0))*1000
            or not np.allclose([actual.min(0),actual.max(0)], [v.min(0),v.max(0)], atol=.0001)):
        raise ValueError((body.name, 'reject recooked support', g))
    return result, g, float((v[low,2]-floor).max())


def support_mesh(target):
    """Object-local shape only. Placement still uses the wrist estimate."""
    import trimesh
    body = target._objs[0].find_component_by_type(physx.PhysxRigidDynamicComponent)
    v = np.vstack([points(shape) for shape in body.collision_shapes])
    if not np.isfinite(v).all() or not geometry(v)["bottom_tilt_deg"] <= .01:
        raise ValueError("unverified support hull")
    return trimesh.convex.convex_hull(v)


def prepare_rear_gap(shelf, products, deck_file):
    """Change the in-memory scene before the initial snapshot, never the source assets."""
    import sapien
    import trimesh
    from full_shelf_visual_probe import matrix
    mesh = trimesh.load(deck_file,force="scene").to_mesh()
    tri = mesh.triangles
    face = (mesh.face_normals[:,2]>.99) & (mesh.area_faces>.10)
    world = matrix(shelf)
    inv = np.linalg.inv(world)
    rows = {}
    counts = [0,0,0]
    for name,actor in products.items():
        index = int(name.split(":")[-1])
        counts[index] += 1
        prior = matrix(actor).copy()
        if index:
            offset = .003*index*world[:3,1]
            original = actor._objs[0].pose
            actor.set_pose(sapien.Pose(p=original.p+offset,q=original.q))
        changed = matrix(actor)
        shift = inv[:3,:3] @ (changed[:3,3]-prior[:3,3])
        if (not np.allclose(shift,[0,.003*index,0],atol=2e-6)
                or not np.allclose(changed[:3,:3],prior[:3,:3],atol=1e-6)):
            raise ValueError(("unexpected row transform",name,shift))
        frame = inv @ changed
        points = support_mesh(actor).vertices @ frame[:3,:3].T + frame[:3,3]
        floor = points[:,2].min()
        soles = points[points[:,2]<=floor+.0001,:2]
        match = face & (abs(tri[:,:,2].mean(1)-floor)<.003)
        if match.sum()<2:
            raise ValueError(("missing support",name,floor,np.unique(tri[face,:,2])))
        xy = tri[match,:,:2].reshape(-1,2)
        if not np.isclose(mesh.area_faces[match].sum(),np.prod(np.ptp(xy,axis=0)),rtol=.005):
            raise ValueError("nonrectangular deck")
        margins = np.minimum(soles.min(0)-xy.min(0),xy.max(0)-soles.max(0))
        center = frame[:2,3]
        center_margin = np.minimum(center-xy.min(0),xy.max(0)-center)
        if min(center_margin)<=0:
            raise ValueError(("center outside deck",name,center_margin))
        rows[name] = dict(shift_mm=(shift*1000).tolist(),margin_mm=(margins*1000).tolist(),
                          center_margin_mm=(center_margin*1000).tolist(),
                          rear_mm=float(1000*(xy[:,1].max()-soles[:,1].max())))
        if index and margins.min()<0:
            raise ValueError(("rear foot exceeds deck",name,margins))
    if counts != [36]*3:
        raise ValueError(counts)
    return dict(counts=counts,rows=rows)


def disk_clearance_bounds(shelf, products):
    """Offline necessary condition for returning upright at original depth, any yaw."""
    from scipy.spatial import ConvexHull
    from full_shelf_visual_probe import matrix
    inv = np.linalg.inv(matrix(shelf))
    def radii(vertices, z):
        # Largest origin-centered disk inside each horizontal hull section.
        planes = ConvexHull(vertices).equations
        n = np.linalg.norm(planes[:,:2],axis=1)
        b = -planes[:,2,None]*z - planes[:,3,None]
        r = np.min(b[n>1e-10]/n[n>1e-10,None],axis=0)
        r[np.any(b[n<=1e-10]<0,axis=0)] = -np.inf
        return r
    result = {}
    for name, first in products.items():
        if not name.endswith(":0"):
            continue
        second = products[name[:-1]+"1"]
        a,b = inv @ matrix(first), inv @ matrix(second)
        front = np.asarray(support_mesh(first).vertices).copy()
        front[:,2] += a[2,3]
        rear = np.asarray(support_mesh(second).vertices) @ b[:3,:3].T
        rear[:,2] += b[2,3]
        z = np.linspace(max(front[:,2].min(),rear[:,2].min())+.0001,
                        min(front[:,2].max(),rear[:,2].max())-.0001,257)
        ra,rb = radii(front,z),radii(rear,z)
        total = np.where((ra>0)&(rb>0),ra+rb,-np.inf)
        j = int(np.argmax(total))
        if not np.isfinite(total[j]):
            raise ValueError("no common product section")
        dx,dy = b[:2,3]-a[:2,3]
        # Give the front center its most favorable lateral displacement.
        x = abs(dx)+.002
        if not (dy>.001 and x<total[j]):
            raise ValueError("unexpected shelf row spacing")
        result[name] = dict(height_m=float(z[j]),radii_mm=[float(ra[j]*1000),float(rb[j]*1000)],
                            delta_mm=[float(dx*1000),float(dy*1000)],
                            inward_upper_mm=float(1000*(dy-np.sqrt(total[j]**2-x**2))))
        # Any point on the second hull inside an inscribed front disk proves overlap.
        # At fixed depth the forbidden lateral interval is convex for each yaw.
        hull = ConvexHull(rear)
        edges = np.unique(np.sort(np.vstack([hull.simplices[:,p] for p in
                                            ([0,1],[1,2],[2,0])]),axis=1),axis=0)
        u,v = rear[edges[:,0]],rear[edges[:,1]]
        ends = []
        for lateral in (-.002,.002):
            best = np.inf
            for t in np.linspace(0.,1.,21):
                points = u + t*(v-u)
                radius = radii(front,points[:,2])
                gap = dy+points[:,1]-.001
                side = dx+points[:,0]-lateral
                best = min(best,float(np.min(np.hypot(side,gap)-radius)))
            ends.append(best*1000)
        result[name]["rear_edge_witness_mm"] = ends
        result[name]["blocked_at_one_mm"] = bool(max(ends)<-1e-4 or result[name]["inward_upper_mm"]<.9999)
    if len(result)!=36:
        raise ValueError("incomplete disk bounds")
    return result


def depth_clearance(shelf, products):
    """Compute first contact by translating the front hull only in the shelf frame."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    from full_shelf_visual_probe import matrix
    inverse = np.linalg.inv(matrix(shelf))
    def planes(actor):
        local = support_mesh(actor).vertices
        frame = inverse @ matrix(actor)
        return ConvexHull(local @ frame[:3,:3].T + frame[:3,3]).equations
    result = {}
    for name, front in products.items():
        if not name.endswith(":0"):
            continue
        a = planes(front)
        b = planes(products[name[:-1]+"1"])
        # Intersect front translated by d along +Y with the stationary second item.
        constraints = np.vstack([np.c_[a[:,:3],-a[:,1]],np.c_[b[:,:3],np.zeros(len(b))]])
        sol = linprog([0.,0.,0.,1.], A_ub=constraints,b_ub=-np.r_[a[:,3],b[:,3]],
                      bounds=[(None,None)]*3+[(-.05,.05)],method="highs",
                      options={"primal_feasibility_tolerance":1.e-9})
        if not sol.success:
            raise ValueError((name, sol.message))
        result[name] = float(sol.x[3]*1000.)
    if len(result) != 36:
        raise ValueError("incomplete front-row audit")
    return result


@contextmanager
def install(mode, out):
    import full_shelf_visual_probe as probe
    original = ActorBuilder.build_physx_component
    trial = probe.trial
    receipts = {}

    def build(self, *args, **kwargs):
        body = original(self, *args, **kwargs)
        name = str(self.name)
        if 'food.' not in name or not isinstance(body, physx.PhysxRigidDynamicComponent):
            return body
        shape, = body.collision_shapes
        v = points(shape)
        before = geometry(v)
        receipts[name] = row = dict(before=before, changed=False)
        import os
        if mode=="recovery" and os.getenv("CONTACT_PROFILE")=="1":
            from profile_collision import compound,SECTIONS
            sku=name.split(":")[0].split(".")[-1]
            source=out/"scene"/"bottles"/(sku+".glb")
            cuts=None
            if sku in SECTIONS and os.getenv("CONTACT_SECTIONS")=="1":
                filename,cuts=SECTIONS[sku]
                if sku!="GenericRedWineBottle":
                    source=os.path.join(os.environ["CONTACT_ASSETS"],filename)
                if before['bottom_tilt_deg']>.01:
                    body,_,_=corrected(body,v)
                    v=points(body.collision_shapes[0])
            if cuts or (source.is_file() and sku not in SECTIONS):
                body,after,count=compound(body,source,v,cuts)
                row.update(changed=True,after=after,compound_parts=count)
                return body
            if os.getenv("CONTACT_SECTIONS")=="1":
                raise ValueError(("unresolved collision profile",name))
        if mode != 'reference' and before['bottom_tilt_deg'] > .01:
            body, after, dz = corrected(body, v)
            row.update(changed=True, after=after, max_change_m=dz)
        return body

    def verify(env,shelf,products,record,key,profile,*args,**kwargs):
        loaded = inventory(env)
        report = dict(mode=mode, models=receipts, loaded=loaded)
        path = out/'base_readback.json'
        path.write_text(json.dumps(report,indent=1))
        if len(receipts)!=108 or len(loaded)!=108:
            raise ValueError(('unexpected stock',len(receipts),len(loaded)))
        if mode != 'reference' and any(r['bottom_tilt_deg']>.01 for r in loaded):
            raise ValueError('unverified shelf support')
        if mode == 'recovery':
            with patch.object(env.unwrapped, "_repaired_shelf_support", True, create=True):
                return trial(env,shelf,products,record,key,profile,*args,**kwargs)
        probe.dataset_reset(env,profile)
        hold = probe.StationHold(env)
        def poses():
            return np.stack([x._objs[0].pose.to_transformation_matrix() for x in products.values()])
        start = poses()
        tilt = np.zeros(len(start))
        shift = tilt.copy()
        for tick in range(1200):
            hold.step()
            cur = poses()
            angle = np.degrees(np.arctan2(np.linalg.norm(cur[:,:2,2],axis=1),cur[:,2,2]))
            tilt = np.maximum(tilt,angle)
            shift = np.maximum(shift,np.linalg.norm(cur[:,:2,3]-start[:,:2,3],axis=1)*1000)
        if mode == "clearance":
            report["first_contact_inward_mm"] = depth_clearance(shelf,products)
            report["upright_any_yaw_bounds"] = disk_clearance_bounds(shelf,products)
        report.update(ticks=1200,hz=env.unwrapped.sim_freq,stock={n:dict(peak_deg=float(t),end_deg=float(a),xy_mm=float(s))
                      for n,t,a,s in zip(products,tilt,angle,shift)})
        path.write_text(json.dumps(report,indent=1,allow_nan=False))
        return dict(peak_deg=float(tilt.max()),peak_xy_mm=float(shift.max()),changed=sum(r['changed'] for r in receipts.values()))

    with patch.object(ActorBuilder,'build_physx_component',build), patch.object(probe,'trial',verify):
        yield
