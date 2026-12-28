"""Collect simulated depth demonstrations from exposed beverage slots; never place in basket."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np
from depth_grasp_contract import SCENE_ROOT, cohort, save_json, tensor_depth

ROOT=Path("/work/robot/robobenchmart-dexgraspvla")
RBM=ROOT.parent/"RoboBenchMart"
PLANNING=ROOT/"versions/unified_transport_v2/adaptive_safe_v17"
REF=ROOT/"data/beverage_shelf_lift800_v2_8fz9ope8"
JOINTS=("torso_lift_joint","l_gripper_finger_joint","r_gripper_finger_joint")
LIFT_SELF_COLLISION_PAIRS=(("bellows_link2","torso_fixed_link"),
                           ("bellows_link2","base_link"),
                           ("torso_fixed_link","torso_lift_link"))
MAX_ARRIVAL_LIFT_ERROR_M=.002
GUARD_EVENTS={"robot_shelf","robot_neighbor","target_neighbor","robot_target_nonfinger","robot_target_prepare"}

def transform(x):
    return np.asarray(x.sp.to_transformation_matrix(),dtype=np.float64)

def cloud(actor):
    return np.asarray(actor.get_collision_meshes(first_only=True).vertices)

def pose(m):
    return sapien.Pose(p=m[:3,3],q=mat2quat(m[:3,:3]))

def scalar(v):
    return collect.as_numpy(v).reshape(-1)[0]

def get_env(scene):
    return collect.gym.make(collect.ENV_ID,robot_uids="ds_fetch_basket",config_dir_path=str(scene),
       num_envs=1,control_mode="pd_joint_pos",sim_backend="cpu",render_backend="cuda:0",
       render_mode="rgb_array",obs_mode="rgb+depth+segmentation",parallel_in_single_scene=False)

def reconstruct_reference():
    """Recreate the starting posture of the previously verified third-row Fanta replay."""
    trace=json.loads((ROOT/"data/fanta_flush_row3_longretreat_2v27aeeb/seed100_row3.json").read_text())
    spec=json.loads((REF/"verification.json").read_text())["replays"][0]
    demos=ROOT/"data/unified_transport_v2/unified_v17"
    with np.load(demos/"train/fanta_000100/recording.npz",allow_pickle=False) as f:
        d={k:f[k] for k in ("scene_dir","seed","setup_actions","robot_state")}
    with np.load(demos/"pilot/fanta_000001/recording.npz",allow_pickle=False) as f:
        arm=f["robot_state"][0,:7].copy()
    env=get_env(str(d["scene_dir"]))
    try:
        env.reset(seed=int(d["seed"]),options={"reconfigure":True})
        b=env.unwrapped
        for action in d["setup_actions"]:
            env.step(action)
        q=collect.as_numpy(b.agent.robot.get_qpos()).copy()
        names=[j.name for j in b.agent.robot.get_active_joints()]
        assert np.max(np.abs(collect.arm_state(b,collect.arm_joint_names(b))-d["robot_state"][0]))<.01
        q[0,[names.index(j) for j in collect.arm_joint_names(b)]]=arm
        q[0,names.index(JOINTS[0])]=trace["lift_after_m"]
        return q,np.asarray(spec["start_root_in_shelf"]),np.asarray(spec["target_in_shelf"])[:3,3]
    finally:
        env.close()

@contextlib.contextmanager
def extended_lift():
    variant=json.loads((REF/"variant.json").read_text())
    from dsynth.robots.ds_fetch import DSFetchBasket as a
    old=(a.urdf_path,a._after_init,a._controller_configs)
    def after_init(self):
        old[1](self)
        links={link.name:link for link in self.robot.get_links()}
        reserved=sum(1<<bit for bit in range(24,27))
        assert all(not (shape.get_collision_groups()[2]&reserved)
                   for link in links.values() for ent in link._objs for shape in ent.collision_shapes)
        # Only these overlapping pieces of the lift mechanism may pass through one another.
        for bit,pair in enumerate(LIFT_SELF_COLLISION_PAIRS,24):
            for name in pair:
                links[name].set_collision_group_bit(group=2,bit_idx=bit,bit=1)
    def configs(self):
        d=old[2].fget(self); b=d["pd_joint_pos"]["body"]
        assert list(b.joint_names)[-1]==JOINTS[0]
        b.stiffness=[b.stiffness,b.stiffness,60000.]
        b.damping=[b.damping,b.damping,1000.]
        b.force_limit=[b.force_limit,b.force_limit,450.]
        return d
    a.urdf_path=variant["extended_robot_urdf"]
    a._after_init=after_init
    a._controller_configs=property(configs)
    try:
        yield
    finally:
        a.urdf_path,a._after_init,a._controller_configs=old

class Rejected(ValueError):
    pass

class PlanningBudget(Rejected):
    pass

class ClosingClearanceRejected(Rejected):
    def __init__(self,message,obstacle,away_world):
        super().__init__(message)
        self.obstacle=obstacle
        self.away_world=away_world

def planning_timeout(signum,frame):
    raise PlanningBudget("episode planning budget expired")

class Capture:
    def __init__(self,env,obs,target,shelf,slot,retain_frames=True,body_target=None):
        self.env,self.obs,self.actor=env,obs,target
        self.unwrapped=b=env.unwrapped
        self.shelf,self.slot=shelf,slot
        self.t=transform(shelf.pose)
        self.inward=self.t[:3,1]
        self.front=float(np.min((cloud(shelf)-self.t[:3,3])@self.inward))
        self.joint_names=collect.arm_joint_names(b)
        self.body=(collect.as_numpy(b.agent.controller.controllers["body"].qpos)[0].copy()
                   if body_target is None else body_target.copy())
        self.origin=collect.fixed_body_state(b)
        self.id=int(scalar(target.per_scene_id))
        self.phase=0
        self.strict_preparation=False
        self.retain_frames=retain_frames
        self.frames={}
        self.events=[]
        self.contacts=set()
        self.target_neighbor_contact=False
        self.max_target_neighbor_impulse=0.
        self.n_bad_hold=0
        self.min_depth_coverage=1.
        self.max_base_drift=0.
        self.max_lift_drift=0.
        self.original=b._after_simulation_step
        def names(o):
            return {getattr(x,"entity",x).name for x in o._objs}
        self.robot=set().union(*(names(x) for x in b.agent.robot.get_links()))
        self.target=names(target)
        self.fixtures=names(shelf)
        self.neighbors=set().union(*(names(x) for x in b.actors["products"].values() if x is not target))
        self.rear_entities=set()

    def register_rear(self,job):
        if job["row"]<3:
            name=row_actor_name(job,job["row"]+1)
            rear=self.unwrapped.actors["products"][name]
            self.rear_collision_name=collect.get_fcl_object_name(rear)
            self.rear_entities={getattr(x,"entity",x).name for x in rear._objs}
    def __enter__(self):
        self.unwrapped._after_simulation_step=self.monitor
        return self
    def __exit__(self,*args):
        self.unwrapped._after_simulation_step=self.original
    def monitor(self):
        self.original()
        for co in self.unwrapped.scene.get_contacts():
            x,y=[getattr(v,"entity",v).name for v in co.bodies]
            if y in self.robot or (y in self.target and x not in self.robot):
                x,y=y,x
            if x in self.robot:
                kind=("robot_shelf" if y in self.fixtures else "robot_neighbor" if y in self.neighbors else
                    "robot_target_prepare" if y in self.target and self.strict_preparation else
                    "robot_target_nonfinger" if y in self.target and "finger" not in x and "gripper_link" not in x else "")
            elif x in self.target and y in self.neighbors:
                kind="target_neighbor"
            else:
                kind=""
            impulse=max((np.linalg.norm(v.impulse) for v in co.points),default=0.)
            if kind and impulse>5e-4:
                # Initial zero-gap contact is permitted only between the target and the rear item.
                if kind!="target_neighbor":
                    self.contacts.add((kind,x,y))
                elif self.phase>=2 and y not in self.rear_entities:
                    self.contacts.add((kind,x,y))
                elif self.phase>=2:
                    self.target_neighbor_contact=True
                    self.max_target_neighbor_impulse=max(self.max_target_neighbor_impulse,float(impulse))
    def read(self,commands):
        b=self.unwrapped
        frame={"state":collect.arm_state(b,self.joint_names),"action":commands[:8],"phase":np.uint8(self.phase),
               "stamp_s":np.float64(len(self.events)/b.control_freq),
               "slot_in_arm":np.linalg.solve(transform(b.agent.torso_lift_link.pose),self.slot).astype(np.float32)}
        for label,camera in (("head",collect.HEAD_CAMERA),("wrist",collect.WRIST_CAMERA)):
            obs=self.obs["sensor_data"][camera]
            raw=collect.as_numpy(obs["depth"])[0]
            if raw.ndim==3 and raw.shape[-1]==1: raw=raw[...,0]
            seg=collect.as_numpy(obs["segmentation"])[0,:,:,0]
            if raw.dtype.kind not in "iu":
                raise RuntimeError(f"Expected integer mm depth, got {raw.dtype}")
            fused,valid,fvalid=tensor_depth(raw,label=="head")
            self.min_depth_coverage=min(self.min_depth_coverage,float(fvalid.mean()))
            frame.update({label+"_depth_raw_mm":np.clip(raw,0,65535).astype(np.uint16),
                          label+"_depth_fused_mm":fused,label+"_valid_raw":valid,
                          label+"_valid_fused":fvalid,label+"_mask":(seg==self.id).astype(np.uint8)})
            for field in ("intrinsic_cv","cam2world_gl"):
                frame[label+"_"+field]=collect.as_numpy(self.obs["sensor_param"][camera][field])[0].copy()
        if self.retain_frames:
            for k,v in frame.items():
                self.frames.setdefault(k,[]).append(v)
        return frame
    def tick(self,q,g):
        command=np.r_[q,g,self.body,0.,0.].astype(np.float32)
        if self.retain_frames:
            self.read(command)
        self.target_neighbor_contact=False
        self.obs,*_=self.env.step(command)
        b=self.unwrapped
        current=collect.fixed_body_state(b)
        self.max_base_drift=max(self.max_base_drift,float(np.linalg.norm(current[-7:-5]-self.origin[-7:-5])))
        self.max_lift_drift=max(self.max_lift_drift,float(abs(current[2]-self.origin[2])))
        if self.max_base_drift>.012 or self.max_lift_drift>.006:
            raise Rejected(f"base or lift drifted during arm-only demo: {self.max_base_drift:.4f}, {self.max_lift_drift:.4f} m")
        if any(t[0] in GUARD_EVENTS for t in self.contacts):
            raise Rejected("unexpected physical contact "+str(sorted(self.contacts)))
        hold=bool(scalar(b.agent.is_grasping(self.actor)))
        clearance=self.front-float(np.max((cloud(self.actor)-self.t[:3,3])@self.inward))
        self.events.append({"held":hold,"clearance_m":clearance,
                            "target_neighbor_contact":self.target_neighbor_contact})
        if self.phase==2 and not hold:
            self.n_bad_hold+=1
            raise Rejected("lost physical grasp on exit")

def path_for(cap,planner,goal,allow_finger=False,escape=False):
    b=cap.unwrapped; pp=planner.planner
    planner.sync_world()
    world=pp.planning_world
    acm=world.get_allowed_collision_matrix()
    name=collect.get_fcl_object_name(cap.actor)
    fingers=("l_gripper_finger_link","r_gripper_finger_link")
    start=collect.arm_state(b,cap.joint_names)[:7].astype(float)
    rear = getattr(cap, "rear_collision_name", None)
    # Front-stop withdrawal leaves same-lane stock free to slide. Allow only
    # contact between the carried item and its immediate follower.
    loose_stock = bool(escape and rear and getattr(cap, "front_stop_only", False))
    if loose_stock:
        acm.set_entry(name, rear, True)
    if allow_finger:
        for f in fingers: acm.set_entry(f,name,True)
    try:
        world.set_qpos_all(start)
        initial=contact_depths(world)
        if initial and not escape:
            raise Rejected("approach starts in collision "+str(initial))
        front_supports = getattr(cap, "front_support_names", ())
        for pair,penetration in initial.items():
            other = next((obj for obj in pair if obj != name), "")
            support_base, separator, actor_id = other.rpartition("_")
            is_front_support = bool(separator and actor_id.isdecimal() and support_base in front_supports)
            support = name in pair and ("mixed_shelf" in other or is_front_support) and penetration <= .003
            tangency=rear is not None and set(pair)=={name,rear} and penetration<=.0035
            if not (support or tangency):
                raise Rejected("not a shallow support contact "+str(initial))
            acm.set_entry(*pair,True)
        try:
            raw=None
            failures=[]
            full=collect.as_numpy(b.agent.robot.get_qpos()).reshape(-1)[4:].copy()
            def exact_joint_path():
                local=planner._transform_pose_for_planning(goal)
                mask=np.ones(len(full),dtype=bool)
                mask[pp.move_group_joint_indices]=False
                status,joint=pp.IK(mplib.Pose(p=local.p,q=local.q),full.copy(),mask,
                                   n_init_qpos=24,return_closest=True)
                if status!="Success":
                    failures.append("IK: "+str(status))
                    return None
                return pp.plan_qpos([joint],full.copy(),time_step=b.control_timestep,
                                    planning_time=1.5,rrt_range=.06,simplify=True)
            for result_fn in (lambda:planner.move_to_pose_with_screw(goal,dry_run=True),exact_joint_path):
                result=result_fn()
                if isinstance(result,dict) and result.get("status")=="Success":
                    path=result["position"]
                    if not 1<=len(path)<=240:
                        failures.append("path length out of bounds")
                        continue
                    final=full.copy()
                    final[pp.move_group_joint_indices]=path[-1]
                    pp.pinocchio_model.compute_forward_kinematics(final)
                    end=planner.world_from_plan*pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
                    error=float(np.linalg.norm(end.p-goal.p))
                    if error<=.012:
                        raw=path
                        break
                    failures.append(f"FK endpoint error {error:.4f} m")
            if raw is None:
                raise Rejected("no exact bounded path: "+str(failures))
        finally:
            for pair in initial: acm.set_entry(*pair,False)
        targets,*_=safe_reference_targets(raw,start,int(b.control_freq),.9,2.5)
        motion_scale=getattr(cap,"motion_scale",1.)
        if motion_scale<1.:
            from depth_grasp_retime import resample_reference
            targets=resample_reference(targets,start,int(b.control_freq),.9*motion_scale,2.5*motion_scale**2,360)
            previous=np.vstack((start,targets[:-1]))
            probes=np.stack(((previous+targets)*.5,targets),axis=1).reshape(-1,7)
        else:
            probes=targets
        validate_contact_escape(world,probes,initial)
        if rear is not None:
            pair=tuple(sorted((name,rear)))
            if pair in initial:
                limit=initial[pair]
                for target in probes:
                    world.set_qpos_all(target)
                    overlap=contact_depths(world).get(pair,0.)
                    if overlap>limit+.00001:
                        raise Rejected("rear-item contact deepened during exit")
                    limit=min(limit,overlap)
        return targets
    finally:
        if allow_finger:
            for f in fingers: acm.set_entry(f,name,False)
        if loose_stock:
            acm.set_entry(name, rear, False)

def go(cap,planner,target,q,g,allow_finger=False,escape=False,execute=True):
    cmd=path_for(cap,planner,sapien.Pose(p=target,q=q),allow_finger,escape)
    if execute:
        for v in cmd: cap.tick(v,g)
        for _ in range(10): cap.tick(cmd[-1],g)
        if np.linalg.norm(collect.get_tcp_pose(cap.unwrapped).p-target)>.02:
            raise Rejected("physical TCP missed endpoint")
    return cmd

def aperture_for(vertices, closing):
    # Fetch normalized command maps to a single finger target in [-.01, .05] m.
    gap=float(np.ptp(vertices@closing))+.010
    return float(np.clip(((gap+.0006)*.5-.020)/.030,-1,1))

def connected_insert(cap,planner,pre,end,orientation,*,retime_budget=None,min_clearance_m=0.,bow_offset=None,
                     close_clearance_m=0.):
    """Solve the constrained goal first, then continue its IK branch back out of the shelf."""
    if not np.isfinite(min_clearance_m) or min_clearance_m<0.:
        raise ValueError("Invalid minimum insertion clearance")
    if bow_offset is not None:
        if retime_budget is None or min_clearance_m<=0.:
            raise ValueError("Curved insertion requires dynamics and clearance budgets")
        from depth_grasp_retime import bowed_waypoints
        waypoints=bowed_waypoints(end,pre,bow_offset)
    else:
        waypoints=np.linspace(end,pre,9)
    planner.sync_world()
    pp=planner.planner
    world=pp.planning_world
    acm=world.get_allowed_collision_matrix()
    name=collect.get_fcl_object_name(cap.actor)
    fingers=("l_gripper_finger_link","r_gripper_finger_link")
    home=collect.as_numpy(cap.unwrapped.agent.robot.get_qpos()).reshape(-1)[4:].copy()
    idx=np.asarray(pp.move_group_joint_indices)
    mask=np.ones(len(home),dtype=bool)
    mask[idx]=False
    hz=int(cap.unwrapped.control_freq)
    start=collect.arm_state(cap.unwrapped,cap.joint_names)[:7]
    world.set_qpos_all(start)
    validate_contact_escape(world,[start],{})

    def solve(p,seed,n,stage):
        goal=planner._transform_pose_for_planning(sapien.Pose(p=p,q=orientation))
        status,q=pp.IK(mplib.Pose(p=goal.p,q=goal.q),seed.copy(),mask,n_init_qpos=n,return_closest=True)
        if status!="Success":
            raise Rejected(f"connected insertion IK at {stage}: {status}")
        pp.pinocchio_model.compute_forward_kinematics(q)
        actual=planner.world_from_plan*pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
        if np.linalg.norm(actual.p-p)>.006 or abs(np.dot(actual.q,orientation))<.999:
            raise Rejected("connected insertion IK endpoint mismatch")
        return q

    try:
        for finger in fingers:
            acm.set_entry(finger,name,True)
        q=solve(end,home,32,"grasp endpoint")
        if close_clearance_m:
            check_close_clearance(cap,planner,q[idx],close_clearance_m)
            for finger in fingers:
                acm.set_entry(finger,name,True)
        branch=[q[idx].copy()]
        for i,p in enumerate(waypoints[1:],1):
            if i==3:
                for finger in fingers:
                    acm.set_entry(finger,name,False)
            qnew=solve(p,q,4,f"outward waypoint {i}")
            if np.max(np.abs(qnew[idx]-q[idx]))>.26:
                raise Rejected("connected insertion changed IK branch")
            for sample in np.linspace(q[idx],qnew[idx],5):
                world.set_qpos_all(sample)
                if contact_depths(world):
                    raise Rejected("connected insertion segment intersects geometry")
            q=qnew
            branch.append(q[idx].copy())
        raw=pp.plan_qpos([q],home.copy(),time_step=1/hz,planning_time=2.,rrt_range=.06,simplify=True)
        if not isinstance(raw,dict) or raw.get("status")!="Success" or not 1<=len(raw["position"])<=240:
            raise Rejected("no collision-free path to connected insertion entry")
        if retime_budget is None:
            entry,*_=safe_reference_targets(raw["position"],start,hz,.9,2.5)
        else:
            from depth_grasp_retime import resample_reference
            entry=resample_reference(raw["position"],start,hz,.9,2.5,retime_budget-3)
        if np.max(np.abs(entry[-1]-branch[-1]))>.012:
            raise Rejected("approach did not end on selected insertion branch")
        if retime_budget is None:
            validate_contact_escape(world,entry,{})
        else:
            previous=np.vstack([start,entry[:-1]])
            probes=np.stack([(previous+entry)*.5,entry],axis=1).reshape(-1,7)
            validate_contact_escape(world,probes,{})
        ordered=np.asarray(branch[::-1])
        # Cartesian IK waypoints are geometric samples, not control-rate actions.
        # Densify before the existing bounded velocity/acceleration check.
        nodes=np.vstack([entry[-1],ordered])
        if retime_budget is None:
            dense=[]
            for a,b in zip(nodes,nodes[1:]):
                d=np.max(np.abs(b-a))
                steps=max(4,int(np.ceil(d*hz/.25)))
                u=np.linspace(0,1,steps+1)[1:,None]
                eased=10*u**3-15*u**4+6*u**5
                dense.extend(a+(b-a)*eased)
            insert,*_=safe_reference_targets(dense,entry[-1],hz,.65,1.75)
            probes=insert
        else:
            from depth_grasp_retime import ease_waypoints
            insert=ease_waypoints(ordered,entry[-1],hz,.65,1.75,retime_budget-len(entry))
            # Check midpoints as well as the command samples on the retimed path.
            previous=np.vstack([entry[-1],insert[:-1]])
            probes=np.stack([(previous+insert)*.5,insert],axis=1).reshape(-1,7)
        full=home.copy()
        permission=[]
        for index,v in enumerate(probes):
            full[idx]=v
            pp.pinocchio_model.compute_forward_kinematics(full)
            point=(planner.world_from_plan*pp.pinocchio_model.get_link_pose(pp.move_group_link_id)).p
            permit=float((point-pre)@cap.inward) >= .70*float((end-pre)@cap.inward)
            permission.append(permit)
            for finger in fingers:
                acm.set_entry(finger,name,permit)
            world.set_qpos_all(v)
            hits=contact_depths(world)
            if hits:
                if retime_budget is None:
                    raise Rejected("retimed insertion intersects geometry")
                raise Rejected(f"retimed insertion probe {index+1}/{len(probes)} intersects geometry; "
                               f"target_fingertip_allowed={permit}; contact_depth_m={hits}")
        if min_clearance_m:
            from depth_grasp_retime import coarse_first_indices
            for index in coarse_first_indices(len(probes)):
                for finger in fingers:
                    acm.set_entry(finger,name,permission[index])
                world.set_qpos_all(probes[index])
                gap=float(world.distance_to_robot_collision())
                if not np.isfinite(gap) or gap<min_clearance_m:
                    raise Rejected(f"Insertion probe {index+1}/{len(probes)} clearance "
                                   f"{gap:.6f} m is below {min_clearance_m:.6f} m")
        return entry,insert
    finally:
        for finger in fingers:
            acm.set_entry(finger,name,False)

def verify_held_exit(cap):
    if len(cap.events)<6 or not all(x["held"] and x["clearance_m"]>=.017 for x in cap.events[-6:]):
        raise Rejected("exit clearance or final hold not verified")
    if any(e["target_neighbor_contact"] for e in cap.events[-6:]):
        raise Rejected("target remains in contact with a neighboring product")
    first_sep=next((i for i,e in enumerate(cap.events) if e["clearance_m"]>=.017 and e["held"]),None)
    if first_sep is not None and any(e["target_neighbor_contact"] for e in cap.events[first_sep:]):
        raise Rejected("target contacts a neighbor once outside the exit plane")


def persist(cap,job,out):
    b=cap.unwrapped
    verify_held_exit(cap)
    arrays={k:np.asarray(val) for k,val in cap.frames.items()}
    if not arrays["head_mask"][0].any():
        raise Rejected("initial head target mask is empty")
    if cap.min_depth_coverage<=0:
        raise Rejected("one sensor frame has no valid depth")
    file=out/f"ep_{job['id']:03d}.npz"
    if file.exists():
        raise FileExistsError(file)
    with file.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,**arrays)
    file.with_suffix(".partial").replace(file)
    return dict(file=file.name,frames=len(cap.events),control_hz=int(b.control_freq),
        camera_keys={"head":collect.HEAD_CAMERA,"wrist":collect.WRIST_CAMERA},
        joint_names=cap.joint_names,exit_clearance_m=cap.events[-1]["clearance_m"],
        min_depth_coverage=cap.min_depth_coverage,max_base_drift_m=cap.max_base_drift,
        max_target_neighbor_impulse_Ns=cap.max_target_neighbor_impulse,
        max_lift_drift_m=cap.max_lift_drift,held_throughout_exit=True,
        final_phase="held_clear_of_shelf",mask_id=cap.id)

def demonstration(env,obs,target,shelf,slot,job,out,profile=0,body_target=None,use_connected_insert=False,
                  lateral_grasp_offset_m=0.,close_ramp_steps=0,*,guarded_sequence=False,
                  prefer_deeper_grasp=False,grasp_selection=None):
    b=env.unwrapped
    with Capture(env,obs,target,shelf,slot,body_target=body_target,retain_frames=out is not None) as cap:
        cap.register_rear(job)
        pp=FrameConsistentPlanner(env,debug=False,vis=False,print_env_info=False,verbose=False,
                                  joint_vel_limits=.9,joint_acc_limits=2.5)
        v=cloud(target)
        lo,hi=v.min(axis=0),v.max(axis=0)
        center=(lo+hi)*.5+lateral_grasp_offset_m*cap.t[:3,0]
        forward=cap.inward
        closing=np.cross(forward,[0.,0.,1.])
        # Aim at the body rather than the narrow neck; same rule for bottles and cans.
        height=hi[2]-lo[2]
        center[2]=lo[2]+(.43,.49,.38)[profile]*height
        g=aperture_for(v,closing)
        arm=collect.arm_state(b,cap.joint_names)[:7]
        if guarded_sequence:
            blocked=check_opening_clearance(cap,pp,g)
            if blocked:
                raise Rejected("Unsafe opening before collection controller approach: "+str(blocked))
            cap.strict_preparation=True
        for _ in range(12):
            cap.tick(arm,g)
        cap.strict_preparation=False
        guesses=[]
        chosen=None
        for tilt in ((0.,-.16,.16),(-.16,0.,.16),(.16,0.,-.16))[profile]:
            vec=np.cos(tilt)*forward+np.array([0,0,np.sin(tilt)])
            radius=float(np.ptp(v@forward))*.5
            depths=(-.76,-.58,-.40)
            for ratio in reversed(depths) if prefer_deeper_grasp else depths:
                depth=ratio*radius
                end=center+forward*depth
                orientation=b.agent.build_grasp_pose(vec,closing,end).q
                pre=end-.155*forward
                try:
                    # Candidate probing is free of simulation steps. A failed executed path is not retried in-place.
                    if use_connected_insert:
                        path,insert=connected_insert(cap,pp,pre,end,orientation)
                    else:
                        path=go(cap,pp,pre,orientation,g,execute=False)
                        insert=None
                except PlanningBudget:
                    raise
                except ValueError as err:
                    guesses.append(str(err));continue
                chosen=(pre,end,orientation,path,insert)
                if grasp_selection is not None:
                    grasp_selection.update(depth_ratio=ratio,depth_m=depth,tilt_rad=tilt,
                                           endpoint_world_m=end.tolist(),opening_command=g)
                break
            if chosen:break
        if not chosen:
            raise Rejected("no approach "+str(list(dict.fromkeys(guesses))))
        pre,end,orientation,path,insert=chosen
        for v in path: cap.tick(v,g)
        for _ in range(12): cap.tick(path[-1],g)
        if np.linalg.norm(collect.get_tcp_pose(b).p-pre)>.02:
            raise Rejected("physical TCP missed pregrasp")
        try:
            if insert is None:
                go(cap,pp,(pre+end)*.5,orientation,g)
                go(cap,pp,end,orientation,g,allow_finger=True)
            else:
                for v in insert:cap.tick(v,g)
                for _ in range(10):cap.tick(insert[-1],g)
                if np.linalg.norm(collect.get_tcp_pose(b).p-end)>.02:
                    raise Rejected("physical TCP missed connected insertion endpoint")
        except Rejected as err:
            raise Rejected("insert: "+str(err)) from err
        cap.phase=1
        where=collect.arm_state(b,cap.joint_names)[:7]
        for opening in np.linspace(g,-1.,close_ramp_steps):
            cap.tick(where,float(opening))
        for _ in range(14): cap.tick(where,-1.)
        if not all(e["held"] for e in cap.events[-(6 if guarded_sequence else 4):]):
            raise Rejected("could not grasp target")
        cap.phase=2
        pp.sync_world()
        world=pp.planner.planning_world
        name=collect.get_fcl_object_name(target)
        world.attach_object(name,pp.planner.robot.get_name(),pp.planner.move_group_link_id,
                            ["gripper_link","l_gripper_finger_link","r_gripper_finger_link"])
        pp.tracked_actor=target;pp.tracked_object_name=name
        if not world.is_object_attached(name):
            raise Rejected("collision model did not attach")
        tcp=collect.get_tcp_pose(b)
        distance=max(.10,.035-cap.events[-1]["clearance_m"])
        # Unload the support at the beginning of the retreat, then maintain a shallow outward/upward path.
        first=tcp.p-.035*forward+np.array([0.,0.,.005])
        go(cap,pp,first,tcp.q,-1.,escape=True)
        dest=tcp.p-distance*forward+np.array([0.,0.,.016])
        go(cap,pp,dest,tcp.q,-1.,escape=True)
        cap.phase=3
        for _ in range(6):cap.tick(collect.arm_state(b,cap.joint_names)[:7],-1.)
        if out is None:
            verify_held_exit(cap)
            return dict(held_clear=True,steps=len(cap.events),max_base_drift_m=cap.max_base_drift,
                        max_lift_drift_m=cap.max_lift_drift,clearance_m=cap.events[-1]["clearance_m"],
                        forbidden_contacts=sorted(cap.contacts))
        return persist(cap,job,out)

def recorded_control(env,job,ref,manifest,out):
    obs,_=env.reset(seed=1,options={"reconfigure":True})
    b=env.unwrapped
    shelf=b.actors["fixtures"]["shelves"][b.active_shelves[0][0]]
    t=transform(shelf.pose)
    robot=b.agent.robot
    q,root,ref_slot=ref
    robot.set_pose(pose(t@root))
    q=q.copy()
    names=[j.name for j in robot.get_active_joints()]
    q[0,names.index(JOINTS[0])]=.4148
    robot.set_qpos(q)
    robot.set_qvel(np.zeros_like(q))
    for p in manifest["placement_records"]:
        if p["level"]==3 and p["column"]==3 and p["row"]<3:
            a=b.actors["products"][p["actor"]]
            a.set_pose(sapien.Pose(p=[18.+p["row"],18.,1.],q=a.pose.sp.q))
    b.scene.update_render()
    obs=b.get_obs()
    target=b.actors["products"][job["actor"]]
    slot=np.eye(4);slot[:3,3]=[ref_slot[0],-.277,ref_slot[2]]
    trace=ROOT/"data/fanta_flush_row3_longretreat_2v27aeeb/seed100_row3.json"
    actions=json.loads(trace.read_text())["trace"]
    with Capture(env,obs,target,shelf,t@slot) as cap:
        for row in actions:
            a=np.asarray(row["action"],dtype=np.float32)
            cap.phase={"close":1,"separate_before_lift":2,"lift_clearance":2,"withdraw":2}.get(row["phase"],0)
            cap.tick(a[:7],a[7])
        return persist(cap,job,out)

def row_actor_name(job,row):
    return job["actor"].rsplit(":",1)[0]+":"+str(row-1)

def prepare_exposed_slot(env,job,ref,manifest,profile=0,settle_steps=15,deep_standoff=False):
    env.reset(seed=1,options={"reconfigure":True})
    b=env.unwrapped;shelf=b.actors["fixtures"]["shelves"][b.active_shelves[0][0]]
    shelf_t=transform(shelf.pose)
    target=b.actors["products"][job["actor"]]
    q,root,ref_slot=ref
    q=q.copy();root=root.copy()
    target_t=np.linalg.solve(shelf_t,transform(target.pose))
    # A fixed standoff in the aisle, with independent physical arrival errors applied before the demonstration.
    du,dv,dyaw,dh=job["errors"]
    root[0,3]+=target_t[0,3]-ref_slot[0]+du
    root[1,3]+=(-.045 if job["level"]==2 else .005)+dv
    setup_advance_m=0.
    if deep_standoff and job["row"]==3:
        setup_advance_m=.13 if job["level"]==2 else .07
        root[1,3]+=setup_advance_m
    theta=np.arctan2(root[1,0],root[0,0])+dyaw
    root[:2,:2]=[[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]]
    names=[j.name for j in b.agent.robot.get_active_joints()]
    i=names.index(JOINTS[0])
    limits=collect.as_numpy(b.agent.robot.qlimits)[0,i]
    h=q[0,i]+(job["level"]-3)*.400
    # Keep the retracted arm above the lower shelf lip before planning down to the target.
    if job["level"]==2:h=(.105,.075,.045)[profile]
    # Lower the nominal shoulder for short cans; preserve a nonzero error tolerance at both travel limits.
    height=job["collision_max_m"][2]-job["collision_min_m"][2]
    h-=max(0.,.27-height)*.28 if job["level"]>2 else 0.
    h=float(np.clip(h,.012,.786))
    q[0,i]=h+dh
    assert limits[0]<=q[0,i]<=limits[1]
    b.agent.robot.set_pose(pose(shelf_t@root))
    b.agent.robot.set_qpos(q);b.agent.robot.set_qvel(np.zeros_like(q))
    for p in manifest["placement_records"]:
        if p["level"]==job["level"] and p["column"]==job["column"] and p["row"]<job["row"]:
            a=b.actors["products"][p["actor"]]
            a.set_pose(sapien.Pose(p=[18.+p["row"],18.,1.],q=a.pose.sp.q))
    body_command=collect.as_numpy(b.agent.controller.controllers["body"].qpos)[0].copy()
    cmd=np.r_[collect.arm_state(b,collect.arm_joint_names(b))[:7],1.,body_command,0.,0.].astype(np.float32)
    obs=None
    for _ in range(settle_steps):obs,*_=env.step(cmd)
    front=float(np.min((cloud(shelf)-shelf_t[:3,3])@shelf_t[:3,1]))
    slot=np.eye(4);slot[:3,3]=[target_t[0,3],front,target_t[2,3]]
    realized=np.linalg.solve(shelf_t,np.asarray(collect.get_base_pose(b).to_transformation_matrix(),dtype=float))
    initial_lift=float(collect.as_numpy(b.agent.robot.get_qpos())[0,i])
    height_error=abs(initial_lift-float(q[0,i]))
    if height_error>MAX_ARRIVAL_LIFT_ERROR_M:
        raise Rejected(f"commanded lift perturbation not reproduced: requested {q[0,i]:.5f}, "
                       f"actual {initial_lift:.5f} m")
    arrival=dict(realized_base_in_shelf=realized.tolist(),realized_initial_lift_m=initial_lift,
                 setup_nominal_advance_m=setup_advance_m,
                 commanded_arrival_lift_m=float(q[0,i]),arrival_lift_error_m=height_error,
                 perturbation_order=["shelf_lateral_m","shelf_depth_m","yaw_rad","lift_m"])
    return obs,target,shelf,shelf_t@slot,body_command,arrival

def check_opening_clearance(cap, planner, grip):
    if not np.isfinite(grip) or not -1. <= grip <= 1.:
        raise ValueError("Invalid opening command")
    robot = cap.unwrapped.agent.robot
    pp = planner.planner
    names = [joint.name for joint in robot.get_active_joints()][4:]
    fingers = [names.index(n) for n in JOINTS[1:]]
    full = collect.as_numpy(robot.get_qpos()).reshape(-1)[4:].copy()
    measured = full[fingers].copy()
    for u in np.linspace(0., 1., 9):
        full[fingers] = measured + u * (.02 + .03 * grip - measured)
        pp.robot.set_qpos(full, True)
        hits = contact_depths(pp.planning_world)
        if hits:
            return dict(fraction=float(u), contacts=[dict(pair=pair, depth_m=depth)
                                                       for pair, depth in sorted(hits.items())])
    return None

def check_close_clearance(cap,planner,arm,minimum_m):
    """Probe the full finger stroke; only fingertips may contact the selected target."""
    if not np.isfinite(minimum_m) or minimum_m<=0.:
        raise ValueError("Closing clearance must be positive")
    robot=cap.unwrapped.agent.robot
    pp=planner.planner
    world=pp.planning_world
    names=[joint.name for joint in robot.get_active_joints()][4:]
    fingers=[names.index(n) for n in JOINTS[1:]]
    full=collect.as_numpy(robot.get_qpos()).reshape(-1)[4:].copy()
    bounds=collect.as_numpy(robot.qlimits)[0,4:][fingers]
    opened=full[fingers].copy()
    closed=np.clip(-.01,bounds[:,0],bounds[:,1])
    target=collect.get_fcl_object_name(cap.actor)
    links=("l_gripper_finger_link","r_gripper_finger_link")
    acm=world.get_allowed_collision_matrix()
    probe=full.copy()
    probe[pp.move_group_joint_indices]=arm
    try:
        for link in links:
            acm.set_entry(link,target,True)
        for fraction in np.linspace(0.,1.,9):
            probe[fingers]=opened+fraction*(closed-opened)
            pp.robot.set_qpos(probe,True)
            hits=contact_depths(world)
            distance=float(world.distance_to_robot_collision())
            if hits or not np.isfinite(distance) or distance<minimum_m:
                from mplib.collision_detection.fcl import DistanceRequest
                nearest=world.distance_robot(DistanceRequest(enable_nearest_points=True))
                pair=[nearest.object_name1,nearest.link_name1,nearest.object_name2,nearest.link_name2]
                away=None
                points=np.asarray(nearest.res.nearest_points,dtype=float)
                robot_name=pp.robot.get_name()
                obstacles={collect.get_fcl_object_name(a):a for a in cap.unwrapped.actors["products"].values()
                           if a is not cap.actor}
                planned_first=nearest.object_name1==robot_name or nearest.object_name2 in obstacles
                planned_second=nearest.object_name2==robot_name or nearest.object_name1 in obstacles
                offset_source=None
                if not hits and planned_first!=planned_second and points.shape==(2,3) and np.isfinite(points).all():
                    delta=points[0]-points[1] if planned_first else points[1]-points[0]
                    length=float(np.linalg.norm(delta))
                    if 1e-6<length<.02:
                        pose=planner.world_from_plan
                        rotated=(pose*mplib.Pose(p=delta/length)).p-pose.p
                        away=np.asarray(rotated,dtype=float)
                        offset_source="closest_points"
                if not hits and away is None:
                    neighbor=next((obstacles[n] for n in (nearest.object_name1,nearest.object_name2)
                                   if n in obstacles),None)
                    if neighbor is not None:
                        side=cap.t[:3,0]
                        separation=float((cap.actor.pose.sp.p-neighbor.pose.sp.p)@side)
                        if abs(separation)>.01:
                            away=np.sign(separation)*side
                            offset_source="adjacent_stock_shelf_lateral"
                raise ClosingClearanceRejected(f"Closing probe {fraction:.3f}: clearance {distance:.6f} m, "
                                              f"required {minimum_m:.6f} m, contacts {hits}, nearest {pair}, "
                                              f"offset_source={offset_source}",
                                              pair,away)
    finally:
        pp.robot.set_qpos(full,True)
        for link in links:
            acm.set_entry(link,target,False)


def prepare_guarded_slot(env, job, ref, manifest, profile=0, deep_standoff=False):
    obs, target, shelf, slot, body, arrival = prepare_exposed_slot(
        env, job, ref, manifest, profile, settle_steps=0, deep_standoff=deep_standoff)
    with Capture(env, obs, target, shelf, slot, retain_frames=False, body_target=body) as cap:
        cap.register_rear(job)
        cap.strict_preparation = True
        planner = FrameConsistentPlanner(env, debug=False, vis=False, print_env_info=False, verbose=False)
        blocked = check_opening_clearance(cap, planner, 1.)
        if blocked:
            raise Rejected("Guarded preparation opening sweep rejected: " + str(blocked))
        q = collect.arm_state(cap.unwrapped, cap.joint_names)[:7]
        for _ in range(15):
            cap.tick(q, 1.)
        robot = cap.unwrapped.agent.robot
        names = [joint.name for joint in robot.get_active_joints()]
        lift = float(collect.as_numpy(robot.get_qpos())[0, names.index(JOINTS[0])])
        lift_error = abs(lift - arrival["commanded_arrival_lift_m"])
        if lift_error > MAX_ARRIVAL_LIFT_ERROR_M:
            raise Rejected(f"Guarded preparation lift error: {lift_error:.5f} m")
        base_world = np.asarray(collect.get_base_pose(cap.unwrapped).to_transformation_matrix(), dtype=float)
        arrival.update(
            preparation_guarded=True,
            preparation_max_base_drift_m=cap.max_base_drift,
            preparation_max_lift_drift_m=cap.max_lift_drift,
            realized_base_in_shelf=np.linalg.solve(cap.t, base_world).tolist(),
            realized_initial_lift_m=lift, arrival_lift_error_m=lift_error,
        )
        return cap.obs, target, shelf, slot, body, arrival


def run_episode(env,job,ref,manifest,out,profile=0,use_connected_insert=False,deep_standoff=False):
    obs,target,shelf,slot,body_command,arrival=prepare_guarded_slot(
        env,job,ref,manifest,profile,deep_standoff=deep_standoff)
    if job.get("sensor_probe"):
        cap=Capture(env,obs,target,shelf,slot)
        cap.read(np.r_[collect.arm_state(cap.unwrapped,cap.joint_names),cap.body,0.,0.])
        data={k:{"shape":list(v[0].shape),"dtype":str(v[0].dtype)} for k,v in cap.frames.items()}
        save_json(out/"sensor_contract.json",data)
        print("RESULT",json.dumps({"sensor_contract":data}),flush=True)
    result=demonstration(env,obs,target,shelf,slot,job,out,profile,body_command,use_connected_insert)
    result.update(arrival)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--mode",choices=("control","probe","arrival","pilot","full"),default="pilot")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--retry-from",type=Path,
                    help="Only collect unresolved IDs from a completed batch with the identical plan")
    ap.add_argument("--connected-insert",action="store_true")
    ap.add_argument("--deep-standoff",action="store_true",
                    help="Use a closer nominal base pose for layer 2 row 3, retaining each arrival perturbation")
    ap.add_argument("--case-id",type=int,nargs="+",help="Run only specific IDs from the frozen pilot plan")
    ap.add_argument("--max-minutes",type=int,default=210)
    args=ap.parse_args()
    signal.signal(signal.SIGALRM,planning_timeout)
    deadline=time.monotonic()+args.max_minutes*60
    path=Path(SCENE_ROOT)
    manifest=json.loads((path/"manifest.json").read_text())
    assert manifest["status"]=="placement_verified"
    jobs=cohort(manifest)
    if args.mode=="control":
        p=next(x for x in manifest["placement_records"] if x["sku"]=="FantaSaborNaranja2L" and x["row"]==3)
        jobs=[{**p,"id":0,"seed":1,"errors":[0.]*4,"split":"diagnostic","geometry":"upright_round"}]
    if args.mode=="probe":
        # Compare bottle and can; include an exposed deeper position.
        jobs=[next(j for j in jobs if j["level"]==l and j["row"]==r and
                   ((j["collision_max_m"][2]-j["collision_min_m"][2])<.18)==can)
              for l,r,can in ((3,1,False),(3,2,True),(2,3,False),(4,1,True))]
        jobs[0]["sensor_probe"]=True
    elif args.mode=="arrival":
        jobs=[next(j for j in jobs if (j["level"],j["row"])==(level,row))
              for level in (2,3,4) for row in (1,2,3)]
    elif args.mode=="full":
        jobs=[];rng=np.random.default_rng(20261115)
        for p in manifest["placement_records"]:
            for _ in range(5):
                i=len(jobs)
                err=rng.uniform(-1,1,4)*np.array([.015,.012,np.deg2rad(1.),.008])
                jobs.append({**p,"id":i,"seed":20262114+i,"errors":err.tolist(),"split":"collect","geometry":"upright_round"})
    if args.retry_from:
        if args.resume or args.mode!="pilot":
            ap.error("--retry-from requires a fresh pilot output directory")
        if json.loads((args.retry_from/"plan.json").read_text())!=jobs:
            raise ValueError("Retry cannot change the locked 50-case cohort")
        cases={j["id"]:j for j in jobs}
        previous=json.loads((args.retry_from/"progress.json").read_text())
        accepted=set()
        for row in previous:
            i=row["job"]["id"]
            if cases.get(i)!=row["job"]:
                raise ValueError(f"Unexpected original job {i}")
            if row["status"]=="accepted":
                if not (args.retry_from/row["file"]).is_file():
                    raise FileNotFoundError(row["file"])
                accepted.add(i)
        jobs=[j for j in jobs if j["id"] not in accepted]
    if args.case_id is not None:
        if args.resume or args.mode!="pilot":
            ap.error("--case-id requires a fresh pilot output directory")
        selected=set(args.case_id)
        if not selected<={j["id"] for j in jobs}:
            raise ValueError("Unknown or already accepted case ID")
        jobs=[j for j in jobs if j["id"] in selected]
    progress=args.output/"progress.json"
    plan=args.output/"plan.json"
    retained={}
    if args.resume:
        if json.loads(plan.read_text())!=jobs:
            raise ValueError("Cannot resume a different cohort")
        for event in json.loads(progress.read_text()) if progress.exists() else []:
            if event["status"]=="accepted":
                if not (args.output/event["file"]).is_file():
                    raise FileNotFoundError(event["file"])
                retained[event["job"]["id"]]=event
            else:
                history=args.output/f"history_{event['job']['id']:03d}.json"
                rows=json.loads(history.read_text()) if history.exists() else []
                save_json(history,[*rows,event])
    else:
        args.output.mkdir(parents=True,exist_ok=False)
        save_json(plan,jobs)
    ref=reconstruct_reference()
    events=list(retained.values())
    with extended_lift():
        env=get_env(path/"scene")
        try:
            env.reset(seed=1,options={"reconfigure":True})
            if hasattr(mplib,"set_global_seed"): mplib.set_global_seed(20261114)
            for j in jobs:
                if time.monotonic()>=deadline:
                    print("STOPPED configured collection budget reached",flush=True)
                    break
                if j["id"] in retained:
                    continue
                if shutil.disk_usage(args.output).free<8*1024**3:
                    raise RuntimeError("Collection stopped: less than 8 GiB free; existing episodes preserved")
                t=time.monotonic()
                event={"job":j,"status":"rejected"}
                try:
                    if args.mode=="arrival":
                        *_,record=prepare_guarded_slot(env,j,ref,manifest)
                    elif args.mode=="control":
                        record=recorded_control(env,j,ref,manifest,args.output)
                    else:
                        attempts=[]
                        for profile in range(3 if args.mode in ("pilot","full") else 1):
                            try:
                                signal.alarm(120)
                                record=run_episode(env,j,ref,manifest,args.output,profile,
                                                   args.connected_insert,args.deep_standoff)
                                attempts.append(dict(profile=profile,status="accepted"))
                                break
                            except ValueError as err:
                                attempts.append(dict(profile=profile,status="rejected",error=str(err)))
                            finally:
                                signal.alarm(0)
                                save_json(args.output/f"attempts_{j['id']:03d}.json",attempts)
                        else:
                            raise Rejected(attempts[-1]["error"])
                    event.update(record)
                    event["status"]="accepted"
                except (Rejected,ValueError) as err:
                    event["error"]=str(err)
                event["seconds"]=round(time.monotonic()-t,2)
                events.append(event)
                save_json(progress,events)
                print("RESULT",json.dumps(event),flush=True)
        finally:env.close()
    print("COMPLETE",args.output,sum(e["status"]=="accepted" for e in events),len(events),flush=True)

def initialize_sim():
    global mplib,sapien,mat2quat,collect,FrameConsistentPlanner
    global contact_depths,validate_contact_escape,safe_reference_targets
    sys.path[:0]=[str(PLANNING),str(ROOT),str(RBM)]
    os.chdir(RBM)
    import mplib
    import sapien
    from transforms3d.quaternions import mat2quat
    import collect_fixed_arm as collect
    from collect_unified_transport import (FrameConsistentPlanner,contact_depths,validate_contact_escape)
    from unified_transport_math import safe_reference_targets

if __name__=="__main__":
    lock=(ROOT/"data/after_contact_collection.lock").open("rb")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert shutil.disk_usage(ROOT).free>=8*1024**3
    initialize_sim()
    main()
