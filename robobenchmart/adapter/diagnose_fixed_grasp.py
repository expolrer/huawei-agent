"""Instrument an expert attempt without relaxing physical success constraints."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

import collect_fixed_arm as collect
from mani_skill.examples.motionplanning.base_motionplanner.utils import get_actor_obb


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--item",choices=["nivea","slam"],required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--standoff",type=float,default=1.35)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--front-grasps",action="store_true")
    p.add_argument("--contact-expert",action="store_true")
    a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    args=argparse.Namespace(env_id="PickToBasketCont"+a.item.title()+"Env",
        scene_dir=collect.RBM_ROOT/"demo_envs"/("pick_to_basket_train" if a.item=="nivea" else "test_unseen_items_pick_to_basket_train"),
        output=a.output,target_rank=a.rank,standoff=a.standoff,torso_extra=0.,stand_lateral=0.,
        allow_setup_lift_failure=True,setup_reachability_search=True,setup_align_ee=False,
        grasp_count=10,approach_step=.025,max_approach_steps=36,min_ik=1,
        grasp_depth=.03,grasp_z_offset=0.,allow_early_ee_failure=True,grasp_rank=0,
        transfer_waypoint=True,transfer_fraction=.5,max_body_drift=.03,max_base_translation=.02)
    os.chdir(collect.RBM_ROOT)
    if a.front_grasps:
        from shelf_grasp_geometry import generate_grasps
        collect.grasp_poses=generate_grasps
    if a.contact_expert:
        from shelf_contact_expert import install
        install()
    original=collect.grasp_snapshot

    def snapshot(base,actor,stage):
        original(base,actor,stage)
        tcp=collect.get_tcp_pose(base)
        obb=get_actor_obb(actor)
        center=np.asarray(obb.primitive.transform)[:3,3]
        inv=np.linalg.inv(tcp.to_transformation_matrix())
        row={"stage":stage,"target_pose":actor.pose.sp.p.tolist(),"tcp_p":tcp.p.tolist(),
             "tcp_rotation":tcp.to_transformation_matrix()[:3,:3].tolist(),
             "object_extents":obb.primitive.extents.tolist(),"object_center":center.tolist(),
             "center_in_tcp":(inv@np.r_[center,1])[:3].tolist(),
             "joint_names":[j.name for j in base.agent.robot.get_active_joints()],
             "qpos":collect.as_numpy(base.agent.robot.get_qpos())[0].tolist()}
        for name in ["finger1_link","finger2_link"]:
            link=getattr(base.agent,name)
            row[name]={"world_p":link.pose.sp.p.tolist(),
                       "local_p":(inv@np.r_[link.pose.sp.p,1])[:3].tolist()}
        try:row["is_grasping"]=bool(collect.as_numpy(base.agent.is_grasping(actor)).reshape(-1)[0])
        except Exception as exc:row["grasp_status_error"]=repr(exc)
        sensor=base.get_obs()["sensor_data"]
        for camera in [collect.HEAD_CAMERA,collect.WRIST_CAMERA]:
            rgb=collect.as_numpy(sensor[camera]["rgb"])[0]
            cv2.imwrite(str(a.output/(stage+"_"+camera+".png")),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        with (a.output/"geometry.jsonl").open("a") as handle:handle.write(json.dumps(row)+"\n")
        print("GEOMETRY "+json.dumps(row),flush=True)

    collect.grasp_snapshot=snapshot
    result=collect.collect_one(a.seed,args)
    (a.output/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":main()
