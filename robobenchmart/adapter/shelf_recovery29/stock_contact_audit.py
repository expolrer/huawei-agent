"""Simulation-only contact observations; no command generation or force threshold."""
import json
import math


ARM_LINKS = ("shoulder_pan_link", "shoulder_lift_link", "upperarm_roll_link",
             "elbow_flex_link", "forearm_roll_link", "wrist_flex_link",
             "wrist_roll_link", "gripper_link", "l_gripper_finger_link",
             "r_gripper_finger_link")


def collision_coverage(stock, links, shelf):
    # This scene uses default groups for products and shelf. Robot self-filter
    # bits must not suppress external contacts.
    if len(stock) != 108 or not shelf or not all(stock.values()):
        raise ValueError("missing stock or shelf collision shapes")
    if not all(links.get(k) for k in ARM_LINKS):
        raise ValueError("missing arm collision shapes")
    external = [*shelf, *(s for shapes in stock.values() for s in shapes)]
    if any(tuple(s.get_collision_groups()) != (1, 1, 0, 0) for s in external):
        raise ValueError("unverified external collision groups")
    for name, shapes in links.items():
        for shape in shapes:
            a,b,_,_ = shape.get_collision_groups()
            if not ((a | b) & 1):
                raise ValueError(f"external contacts filtered for {name}")
    return {k:len(links[k]) for k in ARM_LINKS}


class TouchHistory:
    """Post-step facts only; never feed pose or contact labels to the policy."""
    def __init__(self,initial):
        self.initial=initial
        self.events={}
        self.peak=initial
        self.last=0
        self.free_standing=0
        self.last_angle=initial
        self.last_hand=False

    def sample(self,step,angle,hand,support):
        if step!=self.last+1 or not (0<=angle<=180):
            raise ValueError("incomplete touch history")
        self.last=step
        self.last_angle=angle
        self.last_hand=bool(hand)
        self.peak=max(self.peak,angle)
        events=self.events
        if angle>5:
            events.setdefault("first_tilt",step)
        elif "free_tilt" in events and "second_touch" not in events:
            events.setdefault("returned_before_regrasp",step)
        self.free_standing=self.free_standing+1 if support and not hand and angle<=5 else 0
        if hand:
            if "first_touch" not in events:
                events["first_touch"]=step
                events["upright_at_touch"]=self.initial<=5 and self.peak<=5
            elif "free_tilt" in events and "second_touch" not in events and angle>5:
                events["second_touch"]=step
        elif "first_touch" in events and angle>5 and "free_tilt" not in events:
            events.update(free_tilt=step,free_tilt_deg=angle)

    def retreat_boundary(self,trial):
        """Record the completed probe separately from subsequent grasp attempts."""
        if (trial.get("status")!="shoulder_touch_and_return_verified" or trial.get("stage")!="retreat"
                or not self.last or "first_touch" not in self.events or "probe_end" in self.events):
            raise ValueError("unverified or duplicate probe boundary")
        self.events.update(probe_end=self.last,probe_end_deg=self.last_angle,
                           probe_end_clear=not self.last_hand)

    def report(self,hz):
        return dict(self.events,peak_deg=self.peak,observed_steps=self.last,
                    final_free_standing_ticks=self.free_standing,
                    standing_since=self.last-self.free_standing+1 if self.free_standing else None,
                    standing_one_second=0<hz<=self.free_standing)


def arm_recovery_evidence(trial,audit):
    """Offline sequence evidence, independent of the exit and placement checks."""
    if trial.get("disturbance_source")!="arm_touch_probe" or trial.get("imposed_disturbance")!=[]:
        return "not_verified_arm_contact"
    h=audit["touch_history"]
    if "first_touch" not in h:
        return "not_verified_arm_contact"
    if not h.get("upright_at_touch"):
        return "not_upright_at_first_contact"
    if "first_tilt" not in h:
        return "no_tip_from_upright"
    if ("second_touch" not in h or "returned_before_regrasp" in h
            or not h["first_touch"]<h["first_tilt"]<=h["free_tilt"]<h["second_touch"]):
        return "no_distinct_regrasp"
    if (not h.get("probe_end_clear") or not h.get("probe_end_deg",0)>5
            or not h["free_tilt"]<=h.get("probe_end",0)<h["second_touch"]):
        return "no_verified_retreat_before_regrasp"
    if not (h["standing_one_second"] and h["standing_since"]>h["second_touch"]
            and h["observed_steps"]==audit["steps"]):
        return "no_independent_stand"
    surface=audit.get("surface")
    if (not surface or not audit["disturbance_steps"]
            or surface["steps"]!=audit["steps"]+audit["disturbance_steps"]
            or surface["hits"] or audit["initial_collisions"] or audit["disturbance_collisions"]
            or any(x["kind"] in ("arm_stock","target_stock","arm_shelf") for x in audit["hits"])):
        return "contact_audit_not_clear"
    return "arm_tip_regrasp_and_stand_observed"


class Contacts:
    def __init__(self, stock, target, robot, shelf):
        self.stock, self.target, self.robot, self.shelf = map(set,(stock,target,robot,shelf))
        if (not self.target or not self.target<=self.stock or not robot or
                self.stock & self.robot or (self.stock|self.robot)&self.shelf):
            raise ValueError("ambiguous collision identities")
        self.steps=0
        self.hits={}
        self.near={}
        self.support=set()

    def update(self,contacts):
        self.steps+=1
        hand=supported=False
        for c in contacts:
            a,b=sorted(getattr(x,"entity",x).name for x in c.bodies)
            pair={a,b}
            goods=pair & self.stock
            if len(goods)==2:
                kind="target_stock" if goods & self.target else "stock_stock"
            elif goods and pair & self.robot:
                kind="arm_target" if goods & self.target else "arm_stock"
            elif pair & self.robot and pair & self.shelf:
                kind="arm_shelf"
            elif goods and pair & self.shelf:
                kind="support"
            else:
                continue
            for point in c.points:
                gap=float(point.separation)
                if not math.isfinite(gap):
                    raise ValueError("nonfinite contact gap")
                loaded=False
                if kind!="stock_stock":
                    # A solver contact can carry load before the surfaces overlap.
                    reaction=tuple(getattr(point,"impulse",()))
                    if not all(math.isfinite(float(x)) for x in reaction):
                        raise ValueError("nonfinite solver reaction")
                    loaded=any(float(x)!=0 for x in reaction)
                if kind=="support":
                    if gap<=0 or loaded:
                        self.support.update(goods)
                        supported |= bool(goods & self.target)
                    continue
                if kind=="arm_target" and (gap<=0 or loaded):
                    hand=True
                table=self.near if gap>0 and not loaded else self.hits
                key=(kind,a,b)
                row=table.setdefault(key,dict(kind=kind,pair=[a,b],first=self.steps,min_m=gap))
                row.update(last=self.steps,min_m=min(row["min_m"],gap))
                if loaded and gap>0:
                    row.setdefault("first_loaded_positive_gap",self.steps)
                    row["loaded_positive_gap_m"]=gap
        return hand,supported

    def verdict(self,fallen,standing_ticks,hz,completed):
        forbidden=[r for r in self.hits.values() if r["kind"] in ("arm_stock","target_stock","arm_shelf")]
        return bool(completed and fallen and hz>0 and self.steps>=standing_ticks>=hz
                    and not forbidden and any(r["kind"]=="arm_target" for r in self.hits.values()))

    def report(self):
        return dict(steps=self.steps,hits=list(self.hits.values()),positive_gaps=list(self.near.values()),
                    supported=len(self.support))

    def finish(self, result, initial, final, stable, hz, *, before_motion=None, disturbance=None, surface=None):
        existing=[] if before_motion is None else [
            x for x in before_motion.hits.values() if x["kind"] in ("arm_stock","target_stock","arm_shelf")]
        earlier=[] if disturbance is None else [
            x for x in disturbance.hits.values() if x["kind"] in ("arm_stock","target_stock","arm_shelf")]
        recovery=not existing and self.verdict(initial>5,stable,hz,result is not None)
        passed=recovery and not earlier and (disturbance is None or disturbance.steps>0)
        if surface is not None:
            if disturbance is None or surface["steps"]!=disturbance.steps+self.steps:
                raise ValueError("missing surface observations")
            recovery=recovery and not any(r["phase"]=="recovery" for r in surface["hits"])
            passed=passed and not surface["hits"]
        audit=dict(**self.report(),initial_deg=initial,final_deg=final,standing_ticks=stable,
                   disturbance_collisions=earlier,disturbance_steps=disturbance.steps if disturbance else None,
                   recovery_only_passed=recovery,
                   hz=hz,passed=passed,initial_collisions=existing)
        if surface is not None:
            audit["surface"]=surface
        if result is not None:
            # Retain the controller status for diagnosis, not as a second verdict.
            result["task_success"]=passed
            result["contact_verdict"]={k:audit[k] for k in
                ("passed","steps","initial_deg","final_deg","standing_ticks","hz","initial_collisions",
                 "disturbance_collisions","disturbance_steps","recovery_only_passed")}
            result["contact_verdict"]["collisions"]=[x for x in audit["hits"]
                if x["kind"] in ("arm_stock","target_stock","arm_shelf")]
            if surface is not None:
                result["contact_verdict"]["surface"]=surface
        return audit


def envelope_delta(visual, physical):
    """Signed support differences, including the six axis-aligned bounds."""
    import numpy as np
    i=np.arange(512)
    z=(i+.5)/256-1
    r=np.sqrt(1-z*z)
    a=i*np.pi*(3-np.sqrt(5))
    directions=np.vstack((np.eye(3),-np.eye(3),np.c_[r*np.cos(a),r*np.sin(a),z]))
    def bounds(v):
        v=np.asarray(v,float)
        if not np.isfinite(v).all() or v.ndim!=2 or v.shape[1]!=3 or not len(v):
            raise ValueError("invalid mesh")
        return np.maximum.reduce([(v[j:j+1024]@directions.T).max(0) for j in range(0,len(v),1024)])
    diff=1000*(bounds(physical)-bounds(visual))
    return dict(excess_mm=max(0.,float(diff.max())),missing_mm=max(0.,float(-diff.min())),
                bounds_mm=diff[:6].tolist(),excess_axis=directions[diff.argmax()].tolist(),
                missing_axis=directions[diff.argmin()].tolist())


def front_depth(triangles,axis,grid,step):
    """First surface along parallel rays from either side, in actor coordinates."""
    import numpy as np
    shape=tuple(len(g) for g in grid)
    lo=np.full(shape,np.inf)
    hi=-lo.copy()
    tri=np.roll(np.asarray(triangles,float),-axis,axis=2)
    if not np.isfinite(tri).all():
        raise ValueError("nonfinite triangles")
    origin=np.array([g[0] for g in grid])
    xy=(tri[:,:,1:]-origin)/step
    lower=np.maximum(0,np.ceil(xy.min(1)-1e-8).astype(int))
    size=np.minimum(shape,1+np.floor(xy.max(1)+1e-8).astype(int))-lower
    counts=np.prod(np.maximum(size,0),axis=1)
    # Batch by projected bounding-box size, not triangle count.
    ends=counts.cumsum()
    for start in range(0,int(counts.sum()),100000):
        idx=np.arange(start,min(start+100000,int(ends[-1])))
        k=np.searchsorted(ends,idx,side="right")
        offset=idx-(ends[k]-counts[k])
        i=lower[k,0]+offset//size[k,1]
        j=lower[k,1]+offset%size[k,1]
        a,b,c=xy[k].transpose(1,2,0)
        u,v=b-a
        w,t=c-a
        det=u*t-w*v
        dx,dy=i-a[0],j-a[1]
        valid=np.abs(det)>1e-11
        den=np.where(valid,det,1.)
        s=(dx*t-dy*w)/den
        r=(dy*u-dx*v)/den
        use=valid&(s>=-1e-8)&(r>=-1e-8)&(s+r<=1+1e-8)
        z=tri[k,:,0]
        d=z[:,0]*(1-s-r)+s*z[:,1]+r*z[:,2]
        np.minimum.at(lo,(i[use],j[use]),d[use])
        np.maximum.at(hi,(i[use],j[use]),d[use])
    return lo,hi


def depth_discrepancy(visual,physical,step=.002,*,surface=None,assembly=None):
    import numpy as np
    points=np.vstack((visual,physical)).reshape(-1,3)
    grid=[np.arange(a+step/2,b,step) for a,b in zip(points.min(0),points.max(0))]
    if not all(len(g) for g in grid):
        raise ValueError("empty projection")
    result=[]
    for axis in range(3):
        plane=[grid[(axis+k)%3] for k in (1,2)]
        images=[front_depth(t,axis,plane,step) for t in (visual,physical)]
        for sign,(v,p) in zip((-1,1),zip(*images)):
            common=np.isfinite(v)&np.isfinite(p)
            if not common.any():
                raise ValueError("no shared pixels")
            delta=(p[common]-v[common])*sign
            result.append(dict(direction=sign*(axis+1),common=int(common.sum()),
                physical_only=int((np.isfinite(p)&~common).sum()),
                visual_only=int((np.isfinite(v)&~common).sum()),
                excess_mm=1000*max(0.,float(delta.max())),
                excess_over_3mm=int((delta>.003).sum()),
                missing_mm=1000*max(0.,float(-delta.min()))))
            if surface is not None:
                from trimesh.proximity import closest_point
                mask=np.isfinite(p)&~common
                mask[common]=delta>.003
                i,j=np.nonzero(mask)
                sample=np.roll(np.c_[p[mask],plane[0][i],plane[1][j]],axis,axis=1)
                if len(sample):
                    ids=np.linspace(0,len(sample)-1,min(192,len(sample)),dtype=int)
                    _,dist,_=closest_point(surface,sample[ids])
                    if not np.isfinite(dist).all():
                        raise ValueError("invalid closest surface")
                    result[-1].update(sampled=len(ids),distance_mm=(1000*np.quantile(dist,[.5,.95,1])).tolist(),
                        worst_point_mm=(1000*sample[ids[dist.argmax()]]).tolist())
                    if assembly is not None:
                        reference,frame=assembly
                        world=sample[ids]@frame[:3,:3].T+frame[:3,3]
                        _,other,_=closest_point(reference,world)
                        if not np.isfinite(other).all():
                            raise ValueError("invalid assembled distance")
                        result[-1].update(assembled_mm=(1000*np.quantile(other,[.5,.95,1])).tolist(),
                            assembled_point_mm=(1000*sample[ids[other.argmax()]]).tolist())
    return result


def inspect_envelopes(products,bodies,links,out):
    from scene_alignment_audit import mesh_in_actor_frame
    from bottle_base_probe import points
    import numpy as np
    import os
    assembled=None
    if os.getenv("CONTACT_ARM_ASSEMBLY")=="1":
        import trimesh
        arm=[]
        for link in links:
            if link.name in ARM_LINKS:
                mesh,_=mesh_in_actor_frame(link)
                mesh.update_faces(mesh.nondegenerate_faces(height=1e-8))
                arm.append(mesh.apply_transform(link.pose.sp.to_transformation_matrix()))
        assembled=trimesh.util.concatenate(arm)
    def measure(actor,body):
        visual,_=mesh_in_actor_frame(actor)
        physics=np.vstack([points(s) for s in body.collision_shapes])
        stats=envelope_delta(visual.vertices,physics)
        if os.getenv("CONTACT_DEPTH_CHECK")=="1":
            from scipy.spatial import ConvexHull
            parts=[]
            for shape in body.collision_shapes:
                v=points(shape)
                parts.append(v[ConvexHull(v).simplices])
            assembly=None
            if actor.name in ARM_LINKS:
                visual.update_faces(visual.nondegenerate_faces(height=1e-8))
                if assembled is not None:
                    assembly=(assembled,actor.pose.sp.to_transformation_matrix())
            stats["depth"]=depth_discrepancy(visual.triangles,np.vstack(parts),
                surface=visual if actor.name in ARM_LINKS else None,assembly=assembly)
        return stats
    data=dict(stock={str(n):measure(x,b) for (n,x),b in zip(products.items(),bodies)})
    data["arm"]={x.name:measure(x,x._objs[0]) for x in links if x.name in ARM_LINKS}
    if len(data["stock"])!=108 or set(data["arm"])!=set(ARM_LINKS):
        raise ValueError("incomplete envelope inventory")
    (out/"envelopes.json").write_text(json.dumps(data,indent=1))


def passive_seat_pose(path,key,actor,floor):
    import hashlib
    from pathlib import Path
    import numpy as np
    from full_shelf_supported_transfer import base_first
    raw=Path(path).read_bytes()
    if key!="AppleJuicePET" or hashlib.sha256(raw).hexdigest()!="acca28b94609437b1099bad7cf25d9f237df01456cec88d955f1402f0b2ac73c":
        raise ValueError("unknown passive seat reference")
    screen=json.loads(raw)
    preview=screen["candidates"][screen["checked_recipe"]["candidate_index"]]["carry_preview"]
    probe=preview["touch_probe"]
    label=next((x for x in probe["pairs"][0]["links"] if actor in x),None)
    if not label or not base_first(probe,label,floor):
        raise ValueError("unexpected shelf or actor")
    pose=np.array(preview["hover_pose_shelf"])
    pose[:3,3]=probe["steps"][-1]["origin"]
    return pose


def passive_seat_metrics(history,idx,shelf,reference,hz):
    import numpy as np
    poses=np.linalg.inv(shelf)@np.asarray(history)[:,idx]
    if hz<=0 or len(poses)<=hz or not np.isfinite(poses).all():
        raise ValueError("missing free-standing interval")
    angles=np.degrees(np.arccos(np.clip(poses[:,2,2],-1.,1.)))
    last=poses[-hz:,:3,3]
    return dict(initial_deg=float(angles[0]),final_deg=float(angles[-1]),
                last_second_max_deg=float(angles[-hz:].max()),
                last_second_span_mm=float(np.linalg.norm(np.ptp(last,axis=0))*1000),
                offset_mm=((last[-1]-reference)*1000).tolist())


def seat_pad_limits(previous,hits,label):
    from recovery import Rejected
    fingers={"l_gripper_finger_link","r_gripper_finger_link"}
    for pair,depth in hits.items():
        if label not in pair or not fingers.intersection(pair):
            raise Rejected("unexpected opening contact: "+str(pair))
        if not math.isfinite(depth) or not 0<=depth<=.003:
            raise Rejected("invalid pad overlap")
        if previous is not None and (pair not in previous or depth>previous[pair]+.0001):
            raise Rejected("pad contact renewed or deepened")
    return {pair:min(depth,previous[pair]) if previous is not None else depth for pair,depth in hits.items()}


def seat_at(poses,tick):
    import numpy as np
    from scipy.spatial.transform import Rotation
    if not 0<=tick<=len(poses)-1:
        raise ValueError("seat time out of range")
    i=math.floor(tick)
    u=tick-i
    if not u:
        return poses[i]
    a,b=poses[i:i+2]
    step=Rotation.from_matrix(b[:3,:3]@a[:3,:3].T).as_rotvec()
    result=np.eye(4)
    result[:3,:3]=Rotation.from_rotvec(u*step).as_matrix()@a[:3,:3]
    result[:3,3]=(1-u)*a[:3,3]+u*b[:3,3]
    return result


def seat_geometry(hold,target,frame,seat,planner):
    """Planning-world only. Neither the reconstructed arm nor the replay drives the simulator."""
    from pathlib import Path
    import numpy as np
    from shared_exit import SharedExitCheck
    from shelf_arm_frames import ShelfArmFrames,ShelfCell
    from recovery import Rejected
    from screen_supported_roll_arm96 import bounded_local_ik
    data=json.loads(Path(seat).read_bytes())
    carry=data["candidates"][data["checked_recipe"]["candidate_index"]]["carry_preview"]
    checker=SharedExitCheck(hold.env,target,frame,Path(planner))
    checker.shelf_arm_frames=ShelfArmFrames(checker,ShelfCell(**data["shelf_bounds_m"]))
    fk=checker.pp.pinocchio_model
    def palm(q):
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    arm=checker.indices
    hover=checker.start.copy()
    hover[arm]=carry["arm_path_rad"][-1]
    hover[checker.jaws]=carry["start_closed_jaws_m"]
    dest=palm(hover).copy()
    dest[:3,3]-=checker.scene.plan_from_slot[:3,2]*carry["touch_probe"]["steps"][-1]["drop_m"]
    q,fit=bounded_local_ik(palm,dest,hover,arm,checker.pp.joint_limits)
    if q is None or not np.isfinite(q).all() or np.max(abs(q-hover))>.04:
        raise Rejected("seat IK rejected")
    return checker,carry,data,q,hover,fit


def passive_exit_sweep(hold,target,frame,seat,history,idx,planner):
    import numpy as np
    from shelf_arm_frames import require_arm_frames,measured_exit
    from carry_check import contact_depths,verify_sweep
    from recovery import Rejected
    checker,carry,data,q,hover,fit=seat_geometry(hold,target,frame,seat,planner)
    arm=checker.indices
    poses=np.linalg.inv(frame)@np.asarray(history)[:,idx]
    report=dict(arm_commands=0,fit=fit,closed=q[checker.jaws].tolist(),trials=[])
    for duration in (0.,.5,.35,.25,.20):
        trial=dict(mode="free" if duration else "fixed",duration=duration,stage="opening")
        report["trials"].append(trial)
        try:
            limits=None
            opened=q.copy()
            for i,jaws in enumerate(np.linspace(q[checker.jaws],data["jaw_seed_measured_m"],161)):
                tick=i*duration*hold.env.sim_freq/160
                opened[checker.jaws]=jaws
                checker.place(seat_at(poses,tick),opened)
                hits=contact_depths(checker.world)
                trial.update(sample=i,tick=tick,hits=[(list(k),v) for k,v in hits.items()])
                if i==0:
                    trial["initial"]=trial["hits"]
                trial["previous"]=[] if limits is None else [(list(k),v) for k,v in limits.items()]
                limits=seat_pad_limits(limits,hits,checker.label)
            if limits:
                raise Rejected("contact after full opening")
            trial["stage"]="settle"
            for tick in np.arange(tick+.5,int(hold.env.sim_freq)+.01,.5):
                checker.place(seat_at(poses,tick),opened)
                hits=contact_depths(checker.world)
                if hits:
                    trial.update(tick=tick,hits=[(list(k),v) for k,v in hits.items()])
                    raise Rejected("settling bottle touches open hand")
            trial["stage"]="withdraw"
            reverse=np.asarray(carry["arm_path_rad"])[::-1]
            route=np.vstack((np.linspace(q[arm],hover[arm],8)[1:],reverse[1:]))
            require_arm_frames(checker,q[arm],route,trial)
            trial["sweep"]=verify_sweep(checker.world,q[arm],route,{})
            opened[arm]=route[-1]
            trial["exit"]=measured_exit(checker,opened)
            trial["status"]="clear" if trial["exit"]["clear"] else "still_inside"
        except Rejected as exc:
            trial.update(status="blocked",reason=str(exc))
    return report


def separated_seat_start(q,jaws,contacts,label):
    """Resolve the nominal rigid overlap before adding kinematic shapes."""
    import numpy as np
    from recovery import Rejected
    fingers=["l_gripper_finger_link","r_gripper_finger_link"]
    trial=q.copy()
    for _ in range(61):
        hits=contacts(trial)
        if not hits:
            trial[jaws]+=.0001
            if not contacts(trial):
                return trial
            break
        seat_pad_limits(None,hits,label)
        for joint,finger in zip(jaws,fingers,strict=True):
            if any(finger in pair for pair in hits):
                trial[joint]+=.000025
    raise Rejected("no clear seat start within pad correction range")


def coupled_seat(hold,target,frame,seat,planner,watch,out):
    import numpy as np
    import sapien
    from cola_support_shape_clone import install_pad_clones
    from shelf_arm_frames import require_arm_frames,measured_exit
    from carry_check import contact_depths
    from recovery import Rejected
    checker,carry,data,q,hover,fit=seat_geometry(hold,target,frame,seat,planner)
    arm=checker.indices
    scene,=hold.env.scene.sub_scenes
    bottle,=target._objs
    if abs(scene.get_timestep()-.01)>1e-8 or bottle.name not in watch.target:
        raise Rejected("unexpected seat fixture")
    inv=np.linalg.inv(frame)
    report=dict(status="stopped",arm_commands=0,fit=fit,samples=[],peak_n=0.)
    initial=inv@bottle.pose.to_transformation_matrix()
    def contacts_at(node):
        checker.place(initial,node)
        return contact_depths(checker.world)
    nominal=q.copy()
    q=separated_seat_start(q,checker.jaws,contacts_at,checker.label)
    report["initial"]=dict(xyz=initial[:3,3].tolist(),jaws=q[checker.jaws].tolist(),
                           corrections_m=(q[checker.jaws]-nominal[checker.jaws]).tolist())
    opened=q.copy()
    opened[checker.jaws]=data["jaw_seed_measured_m"]
    reverse=np.asarray(carry["arm_path_rad"])[::-1]
    route=np.vstack((np.linspace(q[arm],hover[arm],8)[1:],reverse[1:]))
    require_arm_frames(checker,q[arm],route,report)
    pads,fk,transform=install_pad_clones(hold,scene,checker,frame@np.linalg.inv(checker.scene.plan_from_slot),q,report)
    watch.robot.update(pads)
    def prepare(joints):
        fk.compute_forward_kinematics(joints)
        for i,body in pads.values():
            body.set_kinematic_target(sapien.Pose(transform(i).astype(np.float32)))
    def observe(joints,phase):
        contacts=scene.get_contacts()
        hand,support=watch.update(contacts)
        forces={k:np.zeros(3) for k in pads}
        for c in contacts:
            names=[x.entity.name for x in c.bodies]
            for k in set(names)&pads.keys():
                for pt in c.points:
                    forces[k]+=(100 if names[0]==k else -100)*np.asarray(pt.impulse)
        loads=[float(np.linalg.norm(f)) for f in forces.values()]
        pose=inv@bottle.pose.to_transformation_matrix()
        checker.place(pose,joints)
        pairs=contact_depths(checker.world)
        tilt=float(np.degrees(np.arccos(np.clip(pose[2,2],-1.,1.))))
        report["samples"].append(dict(phase=phase,hand=hand,support=support,loads=loads,tilt=tilt,
                                      xyz=pose[:3,3].tolist(),contacts=[(list(k),v) for k,v in pairs.items()]))
        report["peak_n"]=max(report["peak_n"],*loads)
        if not np.isfinite(loads).all() or max(loads)>50:
            raise Rejected("pad protection")
        if any(row["kind"] in ("arm_stock","arm_shelf","target_stock") for row in watch.hits.values()):
            raise Rejected("unexpected physical contact")
        for pair in pairs:
            if checker.label not in pair or not {"l_gripper_finger_link","r_gripper_finger_link"}.intersection(pair):
                raise Rejected("unexpected full arm geometry contact")
        if phase not in ("opening","touch") and (hand or pairs):
            raise Rejected("contact after opening")
    original=hold.env._after_simulation_step
    import os
    schedule=[]
    if os.environ.get("PASSIVE_LIGHT_TOUCH")=="1":
        # Take up only the measured free gap, with at most 10 microns of closing travel beyond it.
        schedule.append((q.copy(),"touch"))
        q=q.copy()
        q[checker.jaws]-=[.000010,.000061]
        schedule.append((q.copy(),"touch"))
    schedule.extend((node,"opening") for node in np.linspace(q,opened,21)[1 if schedule else 0:])
    schedule.extend([(opened.copy(),"released")]*100)
    for node in route:
        start=opened.copy()
        opened[arm]=node
        schedule.extend((sub,"withdraw") for sub in np.linspace(start,opened,6)[1:])
    schedule.extend([(opened.copy(),"settle")]*(100-len(schedule)%5+5))
    def callback():
        original()
        observe(*schedule[watch.steps])
        if watch.steps<len(schedule):
            prepare(schedule[watch.steps][0])
    try:
        prepare(schedule[0][0])
        hold.env._after_simulation_step=callback
        for _ in range(len(schedule)//5):
            hold.step()
        if watch.steps!=len(schedule):
            raise Rejected("missing physics tick")
        report["exit"]=measured_exit(checker,opened)
        report["status"]="observed"
    except Rejected as exc:
        report["reason"]=str(exc)
    finally:
        hold.env._after_simulation_step=original
        report["station_errors"]=hold.errors.tolist()
        for _,body in pads.values():
            scene.remove_entity(body.entity)
        report["watch"]=watch.report()
        (out/"coupled_seat.json").write_text(json.dumps(report,allow_nan=False))
    return dict(case="AppleJuicePET",status=report["status"],steps=watch.steps,
                peak_n=report["peak_n"],reason=report.get("reason"))


def pad_first_touch(target_parts, pad, axis):
    """Outward travel to tangency along the jaw axis, positive for overlap."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    axis=np.asarray(axis,float)
    if axis.shape!=(3,) or not np.isclose(np.linalg.norm(axis),1.):
        raise ValueError("invalid translation axis")
    surface=ConvexHull(np.asarray(pad)*1000).equations
    normals=surface[:,:3]
    offsets=[]
    for part in target_parts:
        faces=ConvexHull(np.asarray(part)*1000).equations
        # Common point x inside target and x - travel * axis inside pad.
        matrix=np.vstack((np.c_[faces[:,:3],np.zeros(len(faces))],
                          np.c_[normals,-normals@axis]))
        sol=linprog([0,0,0,-1],A_ub=matrix,b_ub=-np.r_[faces[:,3],surface[:,3]],
                    bounds=(None,None),method="highs")
        if sol.success:
            offsets.append(sol.x[3]/1000)
        elif sol.status!=2:
            raise ValueError("unresolved pad intersection")
    if not offsets or abs(max(offsets))>.002:
        raise ValueError("missing nearby grip")
    return float(max(offsets))


def archived_gravity_series(robot, names, approach, preview, palm, start, gravity):
    """Express gravity along recorded tool rotations in a stationary jig frame."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    paths=[np.asarray(x,float) for x in preview["prefix_arm_paths_rad"]]
    paths.append(np.asarray(preview["arm_path_rad"],float))
    knots=np.vstack([approach[-1],*paths])
    if len(names)!=7 or knots.shape[1]!=7 or not np.isfinite(knots).all():
        raise ValueError("missing archived orientations")
    # Each recorded loaded interval has 20 subframes of 5 simulation ticks.
    q=(knots[:-1,None]+np.diff(knots,axis=0)[:,None]*np.arange(100)[None,:,None]/100).reshape(-1,7)
    q=np.vstack([q,knots[-1]])
    rotation=np.eye(3)
    for i,name in enumerate([*names,"gripper_axis"]):
        joint=robot.find("joint[@name='"+name+"']")
        rpy=np.fromstring(joint.find("origin").get("rpy","0 0 0"),sep=" ")
        rotation=rotation@Rotation.from_euler("xyz",rpy).as_matrix()
        if i<7:
            axis=np.fromstring(joint.find("axis").get("xyz"),sep=" ")
            rotation=rotation@Rotation.from_rotvec(q[:,i,None]*axis).as_matrix()
    # Use the measured terminal frame to remove the unknown base rotation.
    actual=start[:3,:3]@palm[:3,:3]@rotation[0].T@rotation@palm[:3,:3].T
    if not np.allclose(actual[-1],np.asarray(preview["hover_pose_shelf"])[:3,:3],atol=.001):
        raise ValueError("archived end orientation mismatch")
    g=np.asarray(gravity,float)
    series=(start[:3,:3]@actual.transpose(0,2,1))@g
    if not np.allclose(series[0],g) or not np.allclose(np.linalg.norm(series,axis=1),np.linalg.norm(g)):
        raise ValueError("invalid rotated load")
    return np.vstack([series,np.tile(series[-1],(150,1))])


def static_gravity_fixture(hold, target, source, out):
    """Independent contact bench. Each world has just one free object and two fixed pads."""
    import hashlib
    import numpy as np
    import sapien
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    from cola_support_shape_clone import copy_body, copy_shape
    from sapien import physx

    raw=Path(source).read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    data=json.loads(raw)
    plan=data["checked_recipe"]
    row=data["candidates"][plan["candidate_index"]]
    preview=row["carry_preview"]
    link=row["shelf_arm_frames"]["entered_frames"]["gripper_link"]
    if link["sample"]!=0 or data["arm_commands"] or data["closure_commands"]:
        raise ValueError("needs stationary geometric grasp")
    start=np.array(plan["visual_pose_shelf"])
    palm=np.linalg.solve(start,link["shelf_from_frame"])
    asset=out.parent/"fetch_basket_lift800.urdf"
    if asset.read_bytes()!=(Path(source).parents[1]/asset.name).read_bytes():
        raise ValueError("fixture robot mismatch")
    robot=ET.parse(asset)
    from bottle_base_probe import points
    parts=[points(s) for s in target._objs[0].find_component_by_type(
        physx.PhysxRigidDynamicComponent).collision_shapes]
    offsets=[]
    pads=[]
    for side,opening in zip(("l","r"),preview["start_closed_jaws_m"],strict=True):
        name=side+"_gripper_finger_link"
        joint=robot.find("joint[@name='"+side+"_gripper_finger_joint']")
        if joint.find("origin").get("rpy")!="0 0 0" or joint.find("parent").get("link")!="gripper_link":
            raise ValueError("unknown pad frame")
        local=np.eye(4)
        local[:3,3]=np.fromstring(joint.find("origin").get("xyz"),sep=" ")+opening*np.fromstring(
            joint.find("axis").get("xyz"),sep=" ")
        shape,=next(x for x in hold.robot.get_links() if x.name==name)._objs[0].collision_shapes
        mesh=robot.find("link[@name='"+name+"']/collision/geometry/mesh").get("filename")
        pose=palm@local
        axis=pose[:3,:3]@np.fromstring(joint.find("axis").get("xyz"),sep=" ")
        offset=pad_first_touch(parts,points(shape)@pose[:3,:3].T+pose[:3,3],axis)
        offsets.append(offset)
        pose[:3,3]+=offset*axis
        pads.append((name,pose,shape,mesh))
    report=dict(arm_commands=0,source_sha256=digest,fixture="tangent_pads_free_gravity",
                outward_m=offsets,cases=[])
    base=Rotation.from_matrix(start[:3,:3]).as_rotvec()
    dt=1./hold.env.sim_freq
    if abs(dt-.01)>1e-8:
        raise ValueError("unknown fixture step")
    corrections={}
    import os
    preload_mm={"10":.01,"40":.04}[os.environ.get("PASSIVE_FIXTURE_UM","10")]
    report["fixture_preload_mm"]=preload_mm
    cases=[(1.,"left"),(1.,"right"),(1.,"zero_g"),(1.,"both"),(.5,"both"),(0.,"both")]
    if os.getenv("PASSIVE_ROTATING_LOAD")=="1":
        trial,=json.loads((Path(source).parents[1]/"full_shelf_visual_readback.json").read_bytes())["trials"]
        gravity=np.asarray(hold.env.scene.px.get_config().gravity,float)
        series=archived_gravity_series(robot,trial["station"]["arm_joints"],row["approach"]["arm_path_rad"],
                                       preview,palm,start,gravity)
        cases.append((1.,"rotated_load"))
    for fraction,mode in cases:
        config=physx.get_scene_config()
        try:
            physx.set_scene_config(hold.env.scene.px.get_config())
            bench=sapien.Scene([physx.PhysxCpuSystem()])
            bench.set_timestep(dt)
        finally:
            physx.set_scene_config(config)
        pose=np.eye(4)
        pose[:3,:3]=Rotation.from_rotvec(fraction*base).as_matrix()
        entity,body,_=copy_body(bench,target._objs[0])
        entity.set_pose(sapien.Pose(pose.astype(np.float32)))
        body.set_linear_velocity(np.zeros(3))
        body.set_angular_velocity(np.zeros(3))
        body.wake_up()
        if body.disable_gravity or body.kinematic:
            raise ValueError("expected free body")
        if mode=="zero_g":
            body.set_disable_gravity(True)
        for name,local,shape,mesh in pads:
            if mode in ("left","right") and mode[0]!=name[0]:
                continue
            pad=sapien.Entity()
            pad.name=name
            calibrated=local.copy()
            if mode not in ("left","right"):
                # Solver manifold may differ from triangle tangency. Jig only, not a control input.
                calibrated[:3,3]+=palm[:3,1]*(-1 if name[0]=="l" else 1)*corrections[name[0]]
            pad.set_pose(sapien.Pose((pose@calibrated).astype(np.float32)))
            collider=physx.PhysxRigidStaticComponent()
            collider.attach(copy_shape(shape,mesh_source=mesh))
            pad.add_component(collider)
            bench.add_entity(pad)
        trace=[]
        case=dict(initial_deg=float(np.degrees(np.linalg.norm(base)*fraction)),mass=body.mass,
                  mode=mode,trace=trace,first_contacts=[])
        report["cases"].append(case)
        rotating=mode=="rotated_load"
        case["planned_steps"]=len(series) if rotating else 150
        for tick in range(case["planned_steps"]):
            if rotating:
                # Change only the direction of the applied load. No hand or object pose updates.
                center=(entity.pose*body.cmass_local_pose).p
                body.add_force_at_point(((series[tick]-gravity)*body.mass).astype(np.float32),
                                        center,mode="force")
            bench.step()
            loads={name:np.zeros(3) for name,*_ in pads}
            for contact in bench.get_contacts():
                names=[x.entity.name for x in contact.bodies]
                for name in loads.keys() & set(names):
                    for point in contact.points:
                        loads[name]+=np.asarray(point.impulse)*(1 if names[0]==name else -1)/dt
                        if tick==0:
                            case["first_contacts"].append(dict(pad=name[0],gap_mm=1000*float(point.separation),
                                xyz_mm=(1000*np.asarray(point.position)).tolist(),
                                force=float(np.linalg.norm(point.impulse)/dt)))
            force=[float(np.linalg.norm(x)) for x in loads.values()]
            now=entity.pose.to_transformation_matrix()
            angle=float(np.degrees(Rotation.from_matrix(now[:3,:3]@pose[:3,:3].T).magnitude()))
            trace.append(dict(tick=tick+1,loads=force,delta_deg=angle,xyz_mm=(1000*now[:3,3]).tolist()))
            if rotating:
                trace[-1]["gravity"]=series[tick].tolist()
            if max(force)>50 or np.linalg.norm(now[:3,3])>.03:
                case["stop"]="pad protection" if max(force)>50 else "departed fixture"
                break
        if mode in ("left","right"):
            gap=min(p["gap_mm"] for p in case["first_contacts"])
            if abs(gap)>.5:
                raise ValueError("contact manifold out of calibration range")
            corrections[mode[0]]=(-gap-preload_mm)/1000
        report["fixture_corrections_m"]=corrections
        (out/"static_gravity.json").write_text(json.dumps(report,allow_nan=False))


def passive(env,shelf,products,record,key,profile,front,impulse,out,*args,**kwargs):
    import sapien
    import full_shelf_visual_probe as probe
    from full_shelf_active_view import entity_names
    probe.dataset_reset(env,profile)
    hold=probe.StationHold(env)
    links=hold.robot.get_links()
    stock=set().union(*(entity_names(x) for x in products.values()))
    robot=set().union(*(entity_names(x) for x in links))
    if len(stock)!=108:
        raise ValueError("not full shelf")
    watch=Contacts(stock,entity_names(products[record["actor"]]),robot,entity_names(shelf))
    def shapes(body):
        return [dict(type=type(s).__name__,groups=list(map(int,s.get_collision_groups())),
                     margin=float(s.contact_offset),rest=float(s.rest_offset)) for s in body.collision_shapes]
    stock_shapes={n:shapes(x._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent))
                  for n,x in products.items()}
    arm_shapes={x.name:shapes(x._objs[0]) for x in links}
    out.mkdir()
    import numpy as np
    import os
    from bottle_base_probe import points
    margin=os.environ.get("PASSIVE_MARGIN")
    if margin not in (None,"1mm"):
        raise ValueError("unreviewed passive margin")
    bodies=[x._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            for x in products.values()]
    vertices=[np.vstack([points(s) for s in b.collision_shapes]) for b in bodies]
    if os.environ.get("CONTACT_ENVELOPES")=="1":
        inspect_envelopes(products,bodies,links,out)
    deck=shelf._objs[0].find_component_by_type(sapien.physx.PhysxRigidStaticComponent)
    if margin:
        for body in [*bodies,deck,*(link._objs[0] for link in links)]:
            for shape in body.collision_shapes:
                if shape.rest_offset!=0:
                    raise ValueError("nonzero rest offset")
                shape.set_contact_offset(.001)
                if abs(shape.contact_offset-.001)>1e-7:
                    raise ValueError("unverified contact offset")
    def poses():
        return np.stack([b.entity.pose.to_transformation_matrix() for b in bodies])
    fixture=os.getenv("PASSIVE_GRAVITY_FIXTURE")
    if fixture:
        from pathlib import Path
        if Path(fixture).parent.name!=key+"_tip" or margin!="1mm":
            raise ValueError("incorrect static fixture")
        static_gravity_fixture(hold,products[record["actor"]],fixture,out)
    if os.getenv("PASSIVE_LOAD_GEOMETRY")=="1":
        # Per-shape vertices are needed: the compound's overall hull fills in necks.
        def material_shapes(body):
            return [dict(vertices=points(shape).tolist(),
                         static=float(shape.physical_material.static_friction),
                         dynamic=float(shape.physical_material.dynamic_friction))
                    for shape in body.collision_shapes]
        inventory={n:dict(mass_kg=float(body.mass),com=body.cmass_local_pose.p.tolist(),
                          shapes=material_shapes(body))
                   for n,body in zip(products,bodies) if n.endswith(":0")}
        pads={link.name:material_shapes(link._objs[0]) for link in links
              if link.name in ("l_gripper_finger_link","r_gripper_finger_link")}
        if len(inventory)!=36 or len(pads)!=2:
            raise ValueError("incomplete load geometry")
        (out/"load_geometry.json").write_text(json.dumps(dict(stock=inventory,pads=pads,
            gravity=np.asarray(hold.env.scene.px.get_config().gravity).tolist()),allow_nan=False))
    seat=os.environ.get("PASSIVE_SEAT")
    drop_test=os.environ.get("PASSIVE_YOGURT_DROP")=="1"
    if drop_test:
        if (seat or key!="YogurtDrinkBottle" or margin!="1mm" or
                os.getenv("PASSIVE_PAD_TEST") or os.getenv("PASSIVE_EXIT_PLANNER") or fixture):
            raise ValueError("isolated gravity-only yogurt test required")
        # Rigid carry estimate from the posthoc yogurt comparison; never call a motion planner.
        idx=list(products).index(record["actor"])
        frame=probe.matrix(shelf)
        reference=np.linalg.solve(frame,poses()[idx])[:3,3].copy()
        placement=np.array([[0.9447548633198882, -0.32776560294029045, 0.0028349431401047203, 1.0815840647277533], [0.327750029709862, 0.944752083644023, 0.004852416956310895, -0.22425453265431855], [-0.004268538089549942, -0.0036551528429217784, 0.9999842662062606, 1.3804036795493955], [0.0, 0.0, 0.0, 1.0]])
        gap=float((vertices[idx]@placement[2,:3]).min()+placement[2,3]-1.37978196144104)
        if abs(gap-.000480525)>.00001 or np.linalg.norm(placement[:3,3]-reference)>.002:
            raise ValueError(("wrong starting scene",gap,reference))
        bodies[idx].entity.pose=sapien.Pose((frame@placement).astype(np.float32))
        bodies[idx].linear_velocity=np.zeros(3)
        bodies[idx].angular_velocity=np.zeros(3)
        bodies[idx].wake_up()
    if seat:
        from scipy.spatial.transform import Rotation
        if margin!="1mm":
            raise ValueError("seat test requires matched contact offset")
        idx=list(products).index(record["actor"])
        frame=probe.matrix(shelf)
        floor=record["collision_min_m"][2]
        reference=np.linalg.solve(frame,poses()[idx])[:3,3].copy()
        reference[2]=floor
        placement=passive_seat_pose(seat,key,record["actor"],floor)
        gap=float((vertices[idx]@placement[:3,:3].T+placement[:3,3])[:,2].min()-floor)
        if not -.0002<=gap<=.001 or np.linalg.norm(placement[:2,3]-reference[:2])>.002:
            raise ValueError(f"seat geometry mismatch {gap}, {reference}")
        # Independent initial condition only; the arm stays at the dataset start.
        xyz=frame@placement
        bodies[idx].entity.pose=sapien.Pose(p=xyz[:3,3],q=Rotation.from_matrix(xyz[:3,:3]).as_quat()[[3,0,1,2]])
        bodies[idx].linear_velocity=np.zeros(3)
        bodies[idx].angular_velocity=np.zeros(3)
        bodies[idx].wake_up()
        if os.environ.get("PASSIVE_PAD_TEST")=="1":
            return coupled_seat(hold,products[record["actor"]],frame,seat,os.environ["PASSIVE_EXIT_PLANNER"],watch,out)
    history=[poses()]
    support_steps=[]
    original=hold.env._after_simulation_step
    def observe():
        original()
        _,supported=watch.update(hold.env.scene.get_contacts())
        support_steps.append(supported)
        history.append(poses())
    hold.env._after_simulation_step=observe
    try:
        for _ in range(240):
            hold.step()
    finally:
        hold.env._after_simulation_step=original
    result=watch.report()
    if os.environ.get("PASSIVE_STATION_SHAPES")=="1":
        # Keep each physical shape separate: wheels, basket plates and mast are not one hull.
        shelf_inverse=np.linalg.inv(probe.matrix(shelf))
        fixed={}
        for link in links:
            if link.name in ARM_LINKS or not link._objs[0].collision_shapes:
                continue
            transform=shelf_inverse@probe.matrix(link)
            pieces=[(points(s)@transform[:3,:3].T+transform[:3,3]).tolist()
                    for s in link._objs[0].collision_shapes]
            fixed[link.name]=pieces
        torso=next(x for x in links if x.name=="torso_lift_link")
        (out/"station_shapes.json").write_text(json.dumps(dict(case=key,fixed=fixed,
            torso=(shelf_inverse@probe.matrix(torso)).tolist()),allow_nan=False))
    if drop_test:
        hz=int(hold.env.sim_freq)
        result["gravity_only"]=dict(passive_seat_metrics(history,idx,frame,reference,hz),
                                    gap_m=gap,supported_last_second=sum(support_steps[-hz:]),
                                    arm_release=False)
    if seat:
        hz=int(hold.env.sim_freq)
        result["passive_seat"]=dict(passive_seat_metrics(history,idx,frame,reference,hz),
                                    gap_m=gap,supported_last_second=sum(support_steps[-hz:]),
                                    source=seat,arm_release=False)
    np.savez_compressed(out/"motion.npz",poses=history,names=list(products),
                        shelf=probe.matrix(shelf),**{f"v{i}":v for i,v in enumerate(vertices)})
    result.update(margin=margin or "default",hz=hold.env.sim_freq)
    arm_shapes={x.name:shapes(x._objs[0]) for x in links}
    stock_shapes={n:shapes(b) for n,b in zip(products,bodies)}
    result["shelf"]=shapes(deck)
    if not watch.steps:
        raise ValueError("missing physics callbacks")
    (out/"collision.json").write_text(json.dumps(dict(stock=stock_shapes,links=arm_shapes,**result),indent=1))
    if seat and os.environ.get("PASSIVE_EXIT_PLANNER"):
        exit_report=passive_exit_sweep(hold,products[record["actor"]],frame,seat,history,idx,
                                       os.environ["PASSIVE_EXIT_PLANNER"])
        (out/"seat_exit.json").write_text(json.dumps(exit_report,allow_nan=False))
    return dict(case=key,passive=True,steps=watch.steps,links=len(links),supported=result["supported"],
                hits=len(result["hits"]),near=len(result["positive_gaps"]))


def shape_scene_rejection(disturbance,before,surface,*,retreat=None):
    """Simulation admission only: no obstacle identity or pose reaches the visual fit."""
    forbidden={"target_stock","arm_stock","arm_shelf"}
    logs=(disturbance,before) if retreat is None else (disturbance,before,retreat)
    if any(hit["kind"] in forbidden for log in logs for hit in log["hits"]):
        return "physical_collision_before_planning"
    if retreat is not None and (retreat["steps"]<=0 or
            not any(hit["kind"]=="arm_target" for hit in retreat["hits"])):
        return "missing_touch_history"
    if (not surface or disturbance["steps"]<=0 or before["steps"]!=1
            or surface["steps"]!=disturbance["steps"]+(0 if retreat is None else retreat["steps"])):
        return "incomplete_preplanning_audit"
    if surface["hits"]:
        return "surface_collision_before_planning"
    return None


def pre_motion_rejection(scan,disturbance,before,surface):
    replay=getattr(scan,"require_clear_fall",False)
    if not replay and not getattr(scan,"shape_screen_only",False):
        return None
    reason=shape_scene_rejection(disturbance,before,surface)
    if reason:
        return reason
    if replay:
        if disturbance["steps"]!=800 or not surface.get("tests"):
            return "incomplete_preplanning_audit"
        if any(r["kind"]=="arm_target" for log in (disturbance,before) for r in log["hits"]):
            return "target_already_in_contact"
    return None


def post_touch_preview(screen,inputs,result,reason):
    stopped=dict(arm_commands=0,motion_authorized=False)
    if reason:
        return dict(stopped,status="shape_scene_rejected",reason=reason)
    vision=result.get("post_contact_vision",{})
    if vision.get("status")=="upright_no_visible_displacement":
        return dict(stopped,status="already_upright")
    if vision.get("status")=="upright_outside_slot":
        from short_bottle_upright_audit import recenter_precheck
        probe=result.get("empty_trial",{})
        if (probe.get("status")!="shoulder_touch_and_return_verified" or probe.get("stage")!="retreat"
                or not probe.get("touch",{}).get("loaded")):
            return dict(stopped,status="incomplete_retreat")
        return recenter_precheck(vision)
    if not vision.get("side_fall",{}).get("fit"):
        return dict(stopped,status="require_new_view")
    return screen(*inputs,trial=result["empty_trial"])


def recovery_trial(original):
    def run(env,shelf,products,record,key,profile,front,impulse,out,catalog,scan,*args,**kwargs):
        import sapien
        import full_shelf_visual_probe as probe
        import numpy as np
        from full_shelf_active_view import entity_names
        sim=env.unwrapped
        target=products[record["actor"]]
        robot=sim.agent.robot.get_links()
        bodies=[x._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                for x in products.values()]
        deck=shelf._objs[0].find_component_by_type(sapien.physx.PhysxRigidStaticComponent)
        if len(bodies)!=108 or not scan:
            raise ValueError("requires full scene and recovery callback")
        coverage=collision_coverage({n:b.collision_shapes for n,b in zip(products,bodies)},
                                    {x.name:x._objs[0].collision_shapes for x in robot},
                                    deck.collision_shapes)
        for body in [*bodies,deck,*(link._objs[0] for link in robot)]:
            for shape in body.collision_shapes:
                if shape.rest_offset!=0:
                    raise ValueError("unexpected rest offset")
                shape.set_contact_offset(.001)
                if abs(shape.contact_offset-.001)>1e-7:
                    raise ValueError("collision configuration mismatch")
        identities=(set().union(*(entity_names(x) for x in products.values())),
                    entity_names(target),set().union(*(entity_names(x) for x in robot)),entity_names(shelf))
        disturbance=Contacts(*identities)
        import os
        if os.environ.get("SIM_SUPPORT_INVENTORY")=="1":
            from support_tip_screen import save_inventory
            save_inventory(out.parent/(out.name+"_support_inventory.json"),products,bodies,deck,probe.matrix(shelf))
        surface=None
        if os.environ.get("CONTACT_SURFACE")=="1":
            from surface_contact import SurfaceAudit
            surface=SurfaceAudit(products,target,robot,shelf)
        original_step=sim._after_simulation_step
        def monitor_fall():
            original_step()
            disturbance.update(sim.scene.get_contacts())
            if surface is not None:
                surface.sample("disturbance")
        def observe(*inputs):
            sim._after_simulation_step=original_step
            from bottle_base_probe import points
            import trimesh
            import xml.etree.ElementTree as et
            from scipy.spatial import cKDTree
            model=et.parse(out.parent/"fetch_basket_lift800.urdf")
            pads={}
            for link in robot:
                if link.name not in ("l_gripper_finger_link","r_gripper_finger_link"):
                    continue
                collision=model.find(f"link[@name='{link.name}']/collision")
                xyz=np.fromstring(collision.find("origin").get("xyz"),sep=" ")
                mesh=trimesh.load(collision.find("geometry/mesh").get("filename"),force="mesh")
                ref=np.asarray(mesh.vertices)+xyz
                actual=points(link._objs[0].collision_shapes[0])
                pads[link.name]=dict(physical_bounds_mm=(1000*np.array([actual.min(0),actual.max(0)])).tolist(),
                    bounds_error_mm=float(1000*max(np.max(abs(f(actual,0)-f(ref,0))) for f in (np.min,np.max))),
                    hull_vertex_to_source_mm=float(1000*cKDTree(ref).query(actual)[0].max()))
            (out/"pad_mesh.json").write_text(json.dumps(pads))
            # Separate the already disturbed scene from commanded recovery steps.
            before_motion=Contacts(*identities)
            before_motion.update(sim.scene.get_contacts())
            if os.environ.get("CONTACT_POSTHOC_GEOMETRY")=="1":
                # Diagnostics only, never returned to the vision or recovery callback.
                inv=np.linalg.inv(probe.matrix(shelf))
                snapshots={name:(inv@probe.matrix(x)).tolist() for name,x in products.items()}
                parts=[points(shape).tolist() for shape in bodies[list(products).index(record["actor"])].collision_shapes]
                hand={link.name:[points(shape).tolist() for shape in link._objs[0].collision_shapes]
                      for link in robot if link.name in ARM_LINKS}
                (out/"posthoc_geometry.json").write_text(json.dumps(dict(
                    target=record["actor"],poses=snapshots,parts=parts,hand=hand),allow_nan=False))
            (out/"before_motion_contacts.json").write_text(json.dumps(before_motion.report(),indent=1))
            watch=Contacts(*identities)
            previous=sim._after_simulation_step
            def tilt():
                return float(np.degrees(np.arccos(np.clip(probe.matrix(target)[2,2],-1,1))))
            initial=tilt()
            chronology=TouchHistory(initial)
            # Post-run evidence only. Keep physics poses out of the policy and planner.
            trace=os.environ.get("CONTACT_PAD_AUDIT")=="1"
            if trace:
                history=[]
                fingers=[next(x for x in robot if x.name==s+"_gripper_finger_link") for s in ("l","r")]
                meshes=[points(x.collision_shapes[0]) for x in
                        [target._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent),
                         *(x._objs[0] for x in fingers)]]
            stable=0
            result=None
            def sample():
                nonlocal stable
                previous()
                contacts=sim.scene.get_contacts()
                hand,support=watch.update(contacts)
                if surface is not None:
                    surface.sample("recovery")
                if trace:
                    gaps=[np.inf,np.inf]
                    for contact in contacts:
                        pair={getattr(x,"entity",x).name for x in contact.bodies}
                        if not watch.target.intersection(pair):
                            continue
                        for i,finger in enumerate(fingers):
                            if finger.name in pair:
                                gaps[i]=min([gaps[i]]+[float(p.separation) for p in contact.points])
                    history.append(([probe.matrix(x).copy() for x in [target,*fingers]],gaps))
                chronology.sample(watch.steps,tilt(),hand,support)
                stable=chronology.free_standing
            sim._after_simulation_step=sample
            try:
                reason=pre_motion_rejection(scan,disturbance.report(),before_motion.report(),
                                            surface.report() if surface is not None else None)
                if reason:
                    result=dict(status="shape_scene_rejected",reason=reason,arm_commands=0,closure_commands=0)
                    return result
                result=scan(*inputs)
                screen=getattr(scan,"after_touch_screen",None)
                if screen:
                    probe_trial=result.get("empty_trial",{})
                    if (probe_trial.get("status")=="shoulder_touch_and_return_verified"
                            and probe_trial.get("stage")=="retreat" and "first_touch" in chronology.events):
                        chronology.retreat_boundary(probe_trial)
                    reason=shape_scene_rejection(disturbance.report(),before_motion.report(),
                        surface.report() if surface is not None else None,retreat=watch.report())
                    result["shape_preview"]=post_touch_preview(screen,inputs,result,reason)
                    if "entry" in result["shape_preview"]:
                        result["arm_commands"]+=result["shape_preview"]["entry"]["approach_commands"]
                return result
            finally:
                sim._after_simulation_step=previous
                audit=watch.finish(result,initial,tilt(),stable,sim.sim_freq,before_motion=before_motion,
                                   disturbance=disturbance,surface=surface.report() if surface is not None else None)
                audit["arm_shapes"]=coverage
                audit["touch_history"]=chronology.report(sim.sim_freq)
                (out/"recovery_contacts.json").write_text(json.dumps(audit,indent=1))
                if trace and history:
                    np.savez_compressed(out/"pad_audit.npz",poses=np.asarray([x[0] for x in history]),
                                        gaps=[x[1] for x in history],target=meshes[0],left=meshes[1],right=meshes[2])
        sim._after_simulation_step=monitor_fall
        try:
            trial=original(env,shelf,products,record,key,profile,front,impulse,out,catalog,observe,*args,**kwargs)
            if trial.get("disturbance_source")=="arm_touch_probe":
                audit=json.loads((out/"recovery_contacts.json").read_text())
                trial["arm_sequence_evidence"]=arm_recovery_evidence(trial,audit)
            return trial
        finally:
            sim._after_simulation_step=original_step
            (out/"disturbance_contacts.json").write_text(json.dumps(disturbance.report(),indent=1))
            if surface is not None:
                (out/"surface_contacts.json").write_text(json.dumps(surface.report(),indent=1))
    return run


if __name__=="__main__":
    import os
    import shared_wall_batch as batch
    from unittest.mock import patch
    trial=recovery_trial(batch.probe.trial) if os.environ.get("CONTACT_RECOVERY")=="1" else passive
    with patch.object(batch.probe,"trial",trial):
        batch.main()
