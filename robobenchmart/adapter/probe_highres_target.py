"""Render an RGB-only high-resolution grounding probe at the old fixed stand."""
import argparse
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image
from collect_fixed_arm import RBM_ROOT,HEAD_CAMERA,choose_target,preposition,as_numpy
from dsynth.planning.motionplanner import FetchMotionPlanningSapienSolver


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=63)
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output=a.output.resolve()/"nivea";a.output.mkdir(parents=True,exist_ok=True)
    os.chdir(RBM_ROOT)
    env=gym.make("PickToBasketContNiveaEnv",robot_uids="ds_fetch_basket",
                 config_dir_path=str(RBM_ROOT/"demo_envs/pick_to_basket"),
                 num_envs=1,control_mode="pd_joint_pos",sim_backend="cpu",
                 render_mode="rgb_array",obs_mode="rgb+segmentation",parallel_in_single_scene=False,
                 sensor_configs={HEAD_CAMERA:{"width":a.size,"height":a.size}})
    try:
        env.reset(seed=a.seed,options={"reconfigure":True})
        base=env.unwrapped
        name,target=choose_target(base)
        planner=FetchMotionPlanningSapienSolver(env,debug=False,vis=False,print_env_info=False,verbose=False)
        if preposition(base,planner,target,1.05,0.)==-1:raise ValueError("Setup failed")
        sensor=base.get_obs()["sensor_data"][HEAD_CAMERA]
        rgb=as_numpy(sensor["rgb"])[0].astype(np.uint8)
        seg=as_numpy(sensor["segmentation"])[0,:,:,0]
        ids=[int(as_numpy(base.actors["products"][n].per_scene_id).reshape(-1)[0])
             for n in set(base.target_products_df["actor_name"])]
        np.savez_compressed(a.output/f"seed_{a.seed:06d}_initial.npz",rgb=rgb,segmentation=seg,
                            selected_id=int(as_numpy(target.per_scene_id).reshape(-1)[0]),sku_ids=ids)
        Image.fromarray(rgb).save(a.output/f"seed_{a.seed:06d}_rgb.png")
        print({"seed":a.seed,"size":rgb.shape,"target":name},flush=True)
    finally:
        env.close()


if __name__=="__main__":
    main()
