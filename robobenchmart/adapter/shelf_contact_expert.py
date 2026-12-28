"""Physically verified shelf grasp and fixed-body basket release adapter."""
import json
import numpy as np
import sapien

import collect_fixed_arm as collect
from mani_skill.examples.motionplanning.base_motionplanner.utils import get_actor_obb
from shelf_grasp_geometry import generate_grasps


def held(base,actor):
    return bool(collect.as_numpy(base.agent.is_grasping(actor)).reshape(-1)[0])


def execute(base,planner,actor,grasp_count,grasp_rank=0,grasp_depth=.03,
            transfer_waypoint=False,transfer_fraction=.5,grasp_z_offset=0.):
    _,front,poses=generate_grasps(base,actor,grasp_count,grasp_depth,grasp_z_offset)
    planner.planner.planning_world.get_allowed_collision_matrix().set_default_entry(
        collect.get_fcl_object_name(actor),True)
    planner.planner.update_from_simulation()
    reached=False
    for pose in poses:
        if planner.check_IK(pose) and planner.static_manipulation(pose,refine_steps=12)!=-1:
            reached=True
            break
    if not reached:return "grasp_unreachable"
    planner.close_gripper(t=12)
    collect.grasp_snapshot(base,actor,"closed")
    if not held(base,actor):return "contact_not_established"
    tcp=collect.get_tcp_pose(base)
    retreat=sapien.Pose(p=tcp.p-.18*front+np.array([0.,0.,.07]),q=tcp.q)
    if planner.static_manipulation(retreat,refine_steps=8)==-1:return "retreat_unreachable"
    collect.grasp_snapshot(base,actor,"retreated")
    if not held(base,actor):return "contact_lost_on_retreat"
    basket=base.calc_target_pose().sp.p.copy()
    tcp=collect.get_tcp_pose(base)
    if transfer_waypoint:
        xy=tcp.p[:2]+transfer_fraction*(basket[:2]-tcp.p[:2])
        waypoint=sapien.Pose(p=np.r_[xy,max(tcp.p[2],basket[2]+.65)],q=tcp.q)
        transferred=planner.static_manipulation(waypoint,refine_steps=8)!=-1
        if not held(base,actor):return "contact_lost_on_transfer"
        if transferred:
            collect.grasp_snapshot(base,actor,"transferred")
        else:
            print(json.dumps({"event":"optional_transfer_waypoint_unreachable",
                              "fallback":"collision_checked_direct_basket_plan"}),flush=True)
    tcp=collect.get_tcp_pose(base)
    object_center=np.asarray(get_actor_obb(actor).primitive.transform)[:3,3]
    local_center=(np.linalg.inv(tcp.to_transformation_matrix())@np.r_[object_center,1])[:3]
    closing=-collect.get_base_pose(base).to_transformation_matrix()[:3,1]
    down=base.agent.build_grasp_pose(np.array([0.,0.,-1.]),closing,basket)
    orientations=[tcp.q,down.q]
    for height in [.65,.85,.45,1.05]:
        for orientation in orientations:
            rotation=sapien.Pose(q=orientation).to_transformation_matrix()[:3,:3]
            position=basket+np.array([0.,0.,height])-rotation@local_center
            goal=sapien.Pose(p=position,q=orientation)
            if not planner.check_IK(goal):continue
            if planner.static_manipulation(goal,refine_steps=15)==-1:continue
            if not held(base,actor):return "contact_lost_at_basket"
            center=np.asarray(get_actor_obb(actor).primitive.transform)[:3,3]
            error=float(np.linalg.norm(center[:2]-basket[:2]))
            print(json.dumps({"event":"basket_release_alignment","xy_error":error,"height":height}),flush=True)
            if error>.06:return "release_not_aligned"
            collect.grasp_snapshot(base,actor,"at_basket")
            planner.open_gripper(t=12)
            planner.idle_steps(t=45)
            collect.grasp_snapshot(base,actor,"released")
            return "executed"
    return "basket_unreachable"


def install():
    collect.grasp_poses=generate_grasps
    collect.execute_arm_only=execute
