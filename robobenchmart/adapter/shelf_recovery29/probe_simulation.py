"""Start the exact archived shelf in a private working copy; never command motion."""

import argparse
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np


def renderer_probe(backend):
    import sapien

    device = sapien.Device(backend)
    scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(device)])
    scene.set_ambient_light([.5, .5, .5])
    scene.add_directional_light([1., -.3, -.5], [2., 2., 2.])
    builder = scene.create_actor_builder()
    material = sapien.render.RenderMaterial()
    material.base_color = [.9, .2, .1, 1.]
    builder.add_box_visual(half_size=[.1, .1, .1], material=material)
    box = builder.build_static(name="renderer_probe_box")
    box.set_pose(sapien.Pose([.65, 0, 0]))
    cam = scene.add_camera("probe", 64, 48, 1.0, .05, 3.)
    scene.update_render()
    cam.take_picture()
    z = -np.asarray(cam.get_picture("Position"))[..., 2]
    color = np.asarray(cam.get_picture("Color"))[..., :3]
    visible = np.isfinite(z) & (z > .05) & (z < 2.9)
    n = int(visible.sum())
    if n < 20 or not np.isfinite(color).all() or float(color[visible].max()) < .01:
        raise RuntimeError(f"{backend} renderer is blank: {n} visible depth pixels")
    print(json.dumps({"renderer": backend, "valid_depth_pixels": n, "shape": list(z.shape)}), flush=True)


def stage_scene(assets, case, out, *, complete_shelf=False):
    import yaml

    if out.exists():
        raise FileExistsError(out)
    rbm = assets / "RoboBenchMart"
    src = assets / "shelf" / "scene" if complete_shelf else assets / "cases" / case / "scene"
    out.mkdir()
    dst = out / "scene"
    shutil.copytree(src, dst)
    # These are the three named sources in the archived deployment. No other
    # absolute file references may silently fall back to a different model.
    rbm_prefix = "/work/robot/RoboBenchMart/"
    shelf_prefix = "/work/robot/robobenchmart-dexgraspvla/data/assorted_beverage_shelf_v4_179rht7v/"

    def relocate(x):
        if isinstance(x, dict):
            return {k:relocate(v) for k,v in x.items()}
        if isinstance(x, list):
            return [relocate(v) for v in x]
        if isinstance(x,str) and x.startswith(rbm_prefix):
            return str(rbm / x[len(rbm_prefix):])
        if isinstance(x,str) and x.startswith(shelf_prefix):
            return str(assets / "shelf" / x[len(shelf_prefix):])
        if isinstance(x,str) and x.startswith(("/work/operator/", "/work/storage/")):
            path = Path(x)
            if "bottles" in path.parts:
                bottle = dst / "bottles" / path.name
                if bottle.is_file(): return str(bottle)
            raise ValueError(f"unmapped fixture or model reference: {x}")
        return x

    config=dst/"input_config.yaml"
    doc=relocate(yaml.safe_load(config.read_text()))
    doc["assets"]["assets_dir_path"]=str(rbm/"assets")
    config.write_text(yaml.safe_dump(doc, sort_keys=False))
    urdf=ET.parse(assets/"lift/robot/fetch_basket_lift800.urdf")
    for el in urdf.iter("mesh"):
        if "filename" in el.attrib:
            file=relocate(el.attrib["filename"])
            if Path(file).is_absolute() and not Path(file).is_file():
                raise FileNotFoundError(file)
            el.set("filename",file)
    robot=out/"fetch_basket_lift800.urdf"
    urdf.write(robot,encoding="unicode")
    return rbm,dst,robot


@contextmanager
def gpu_render_cpu_readback():
    import sapien
    import torch
    from mani_skill.envs.sapien_env import BaseEnv
    from mani_skill.utils import common
    from mani_skill.utils.structs.render_camera import RenderCamera

    if torch.version.cuda is not None:
        yield
        return

    original_picture = RenderCamera.get_picture
    original_observe = BaseEnv._get_obs_sensor_data

    def read_picture(camera, names):
        if not camera.scene.gpu_sim_enabled and camera.scene.backend.render_backend == "sapien_cuda":
            # Preserve the SAPIEN textures and ManiSkill transforms, only change the copy device.
            if len(camera._render_cameras) != 1:
                raise ValueError("CPU readback expects one simulation camera")
            if isinstance(names, str):
                names = [names]
            return [common.to_tensor(camera._render_cameras[0].get_picture(name))[None, ...] for name in names]
        return original_picture(camera, names)

    class ObservationBackend:
        render_device = sapien.Device("cpu")

        def __init__(self, wrapped):
            self.wrapped = wrapped

        def __getattr__(self, name):
            return getattr(self.wrapped, name)

    def observe(env, *args, **kwargs):
        if env.scene.gpu_sim_enabled or env.backend.render_backend != "sapien_cuda":
            return original_observe(env, *args, **kwargs)
        original_backend = env.backend
        # The native get_picture copy already waits for the frame on the host.
        # Keep scene.backend and the rendering device unchanged.
        env.backend = ObservationBackend(original_backend)
        try:
            return original_observe(env, *args, **kwargs)
        finally:
            env.backend = original_backend

    RenderCamera.get_picture = read_picture
    BaseEnv._get_obs_sensor_data = observe
    try:
        yield
    finally:
        BaseEnv._get_obs_sensor_data = original_observe
        RenderCamera.get_picture = original_picture


@contextmanager
def archived_lift(agent_class, urdf):
    old_path, after_init, controllers = (agent_class.urdf_path, agent_class._after_init,
                                         agent_class._controller_configs)
    # Same three overlapping mechanism pairs as the archived extended-lift runtime.
    pairs = (("bellows_link2", "torso_fixed_link"), ("bellows_link2", "base_link"),
             ("torso_fixed_link", "torso_lift_link"))

    def configure_links(agent):
        after_init(agent)
        links = {link.name: link for link in agent.robot.get_links()}
        reserved = sum(1 << bit for bit in range(24, 27))
        if any(shape.get_collision_groups()[2] & reserved for link in links.values()
               for entity in link._objs for shape in entity.collision_shapes):
            raise ValueError("archived lift collision bits are already in use")
        for bit, pair in enumerate(pairs, 24):
            for name in pair:
                links[name].set_collision_group_bit(group=2, bit_idx=bit, bit=1)

    def configure_controllers(agent):
        configs = controllers.fget(agent)
        body = configs["pd_joint_pos"]["body"]
        if body.joint_names[-1] != "torso_lift_joint":
            raise ValueError("archived body controller no longer ends with the lift")
        body.stiffness = [body.stiffness, body.stiffness, 60000.]
        body.damping = [body.damping, body.damping, 1000.]
        body.force_limit = [body.force_limit, body.force_limit, 450.]
        return configs

    agent_class.urdf_path = str(urdf)
    agent_class._after_init = configure_links
    agent_class._controller_configs = property(configure_controllers)
    try:
        yield
    finally:
        agent_class.urdf_path = old_path
        agent_class._after_init = after_init
        agent_class._controller_configs = controllers


def verify_wrist_sampling(obs):
    """Check native pinhole intrinsics before any half-pixel conversion."""
    from dataset_station import as_array
    k=as_array(obs["sensor_param"]["fetch_hand"]["intrinsic_cv"])[0]
    expected=np.array([[82.187851,0.,128.],[0.,82.187851,128.],[0.,0.,1.]])
    data=obs["sensor_data"]["fetch_hand"]
    if (k.shape!=(3,3) or not np.allclose(k,expected,atol=.001,rtol=0.)
            or any(tuple(data[key].shape[:3])!=(1,256,256) for key in ("rgb","depth"))):
        raise ValueError("wrist resolution or calibrated field of view changed")


@contextmanager
def paired_wrist(agent):
    from copy import copy
    original=agent._sensor_configs
    def configs(self):
        sensors=list(original.__get__(self,agent))
        wrist,=[s for s in sensors if s.uid=="fetch_hand"]
        detail=copy(wrist)
        detail.uid="fetch_hand_detail"
        detail.width=detail.height=256
        if os.environ.get("SIM_LEVEL_STEREO_DETAIL")=="1":
            right,=[s for s in sensors if s.uid=="right_base_camera_link"]
            if (right.width,right.height)!=(256,256):
                raise ValueError("unexpected right camera geometry")
            stereo=copy(right)
            stereo.uid="right_level_detail"
            stereo.width=stereo.height=512
            if os.getenv("SIM_HOVER_RASTER")=="1":
                if os.getenv("SIM_HOVER_WITNESS")!="1" or os.getenv("SIM_PAD_WRIST_DETAIL")=="1":
                    raise ValueError("separate hover witness required")
                hover=copy(wrist)
                hover.uid="hover_wrist_detail"
                hover.width=hover.height=512
                return sensors+[detail,stereo,hover]
            if os.environ.get("SIM_PAD_WRIST_DETAIL")=="1":
                if (os.environ.get("SIM_PAD_REAR_DETAIL")!="1"
                        or os.environ.get("CONTACT_PAD_CYCLE")!="1"
                        or os.environ.get("CONTACT_PAD_RECENTER")=="1"):
                    raise ValueError("detail camera restricted to isolated pad review")
                rear=copy(wrist)
                rear.uid="pad_wrist_detail"
                rear.width=rear.height=512
                return sensors+[detail,stereo,rear]
            return sensors+[detail,stereo]
        return sensors+[detail]
    agent._sensor_configs=property(configs)
    try:
        yield
    finally:
        agent._sensor_configs=original


def pad_wrist_observation(obs):
    """Read the independent native wrist raster without changing the original observations."""
    return native_wrist_observation(obs,"pad_wrist_detail")


def native_wrist_observation(obs,extra):
    from dataset_station import as_array
    detail=level_observation(obs)
    key="fetch_hand"
    if detail is obs or extra not in obs["sensor_param"]:
        raise ValueError(f"missing native camera: {extra}")
    verify_wrist_sampling(detail)
    ref=detail["sensor_param"][key]
    high=obs["sensor_param"][extra]
    expected=np.diag([2.,2.,1.])@as_array(ref["intrinsic_cv"])[0]
    if (not np.allclose(as_array(ref["cam2world_gl"]),as_array(high["cam2world_gl"]),rtol=0,atol=1e-6)
            or not np.allclose(expected,as_array(high["intrinsic_cv"])[0],rtol=0,atol=.001)
            or any(tuple(obs["sensor_data"][extra][kind].shape)!=(1,512,512,c)
                   for kind,c in (("depth",1),("rgb",3)))):
        raise ValueError(f"inconsistent wrist calibration: {extra}")
    return {field:dict(detail[field],fetch_hand=obs[field][extra])
            for field in ("sensor_param","sensor_data")}


def level_observation(obs):
    """Keep the approach/hover cameras intact. Sample finer rays during leveling."""
    detail=landing_observation(obs)
    if os.environ.get("SIM_LEVEL_STEREO_DETAIL")!="1":
        return detail
    from dataset_station import as_array
    key,extra="right_base_camera_link","right_level_detail"
    low,high=(obs["sensor_param"][k] for k in (key,extra))
    expected=np.diag([2.,2.,1.])@as_array(low["intrinsic_cv"])[0]
    if (detail is obs or not np.allclose(as_array(low["cam2world_gl"]),as_array(high["cam2world_gl"]),rtol=0,atol=1e-6)
            or not np.allclose(expected,as_array(high["intrinsic_cv"])[0],rtol=0,atol=.001)
            or any(tuple(obs["sensor_data"][k][kind].shape[:3])!=(1,n,n)
                   for k,n in ((key,256),(extra,512)) for kind in ("depth","rgb"))):
        raise ValueError("inconsistent right camera calibration")
    for field in ("sensor_data","sensor_param"):
        detail[field][key]=obs[field][extra]
    return detail


def landing_observation(obs):
    """Use the co-located native sensor for landing only; never resize approach frames."""
    if os.environ.get("SIM_LANDING_DETAIL")!="1":
        return obs
    from dataset_station import as_array
    params=obs["sensor_param"]
    low,high=params["fetch_hand"],params["fetch_hand_detail"]
    expected=np.diag([2.,2.,1.])@as_array(low["intrinsic_cv"])[0]
    if (tuple(obs["sensor_data"]["fetch_hand"]["depth"].shape[:3])!=(1,128,128)
            or not np.allclose(as_array(low["cam2world_gl"]),as_array(high["cam2world_gl"]),rtol=0,atol=1e-6)
            or not np.allclose(expected,as_array(high["intrinsic_cv"])[0],rtol=0,atol=.001)):
        raise ValueError("inconsistent co-located wrist calibration")
    detail={k:dict(obs[k],fetch_hand=obs[k]["fetch_hand_detail"]) for k in ("sensor_data","sensor_param")}
    verify_wrist_sampling(detail)
    return detail


@contextmanager
def open_scene(assets, case, out, backend, *, obs_mode="rgb+depth", complete_shelf=False, prepare_scene=None,
               prepare_robot=None, sim_config=None):
    if complete_shelf and case is not None:
        raise ValueError("the complete shelf must not select an archived case scene")
    rbm,scene,urdf=stage_scene(assets,case,out,complete_shelf=complete_shelf)
    if prepare_scene is not None:
        prepare_scene(rbm, scene)
    if prepare_robot is not None:
        prepare_robot(urdf)
    sys.path.insert(0,str(rbm))
    previous_directory = Path.cwd()
    os.chdir(rbm)
    from dsynth.robots.ds_fetch import DSFetchBasket
    import dsynth.envs
    import gymnasium as gym

    if case == "CherrySodaCan":
        from dsynth.envs.pick_to_basket import PickToBasketContFantaEnv

        with (scene / "scene_items.csv").open(newline="") as handle:
            labels = {row["product_name"] for row in csv.DictReader(handle)
                      if row["asset_name"].rsplit(".", 1)[-1] == case}
        if len(labels) != 1:
            raise ValueError("archived case does not identify a unique simulator reset label")
        # Required by the benchmark reset; never passed to recovery perception.
        PickToBasketContFantaEnv.TARGET_PRODUCT_NAME = labels.pop()
    try:
        from contextlib import nullcontext
        dual=os.environ.get("SIM_LANDING_DETAIL")=="1"
        if dual and (not complete_shelf or obs_mode!="rgb+depth+segmentation" or os.environ.get("SIM_NATIVE_WRIST_256")=="1"):
            raise ValueError("dual wrist requires native full shelf simulation")
        with archived_lift(DSFetchBasket, urdf), (paired_wrist(DSFetchBasket) if dual else nullcontext()):
            options = {} if sim_config is None else {"sim_config": sim_config}
            high_res=os.environ.get("SIM_NATIVE_WRIST_256")=="1"
            if high_res:
                if not complete_shelf or obs_mode!="rgb+depth+segmentation":
                    raise ValueError("native wrist comparison requires full shelf RGB-D")
                options["sensor_configs"]={"fetch_hand":{"height":256,"width":256}}
            env = gym.make("PickToBasketContFantaEnv", robot_uids="ds_fetch_basket",
                           config_dir_path=str(scene), num_envs=1, control_mode="pd_joint_pos",
                           sim_backend="cpu", render_backend=backend, render_mode="rgb_array",
                           obs_mode=obs_mode, parallel_in_single_scene=False, **options)
            try:
                obs, _ = env.reset(seed=1, options={"reconfigure":True})
                if high_res:
                    verify_wrist_sampling(obs)
                if dual:
                    landing_observation(obs)
                yield env, obs
            finally:
                env.close()
    finally:
        os.chdir(previous_directory)
        sys.path.remove(str(rbm))


def scene_probe(assets, case, out, backend, calibration=None):
    with open_scene(assets, case, out, backend) as (env, obs):
        station = None
        if calibration is not None:
            from dataset_station import archive_profile, capture, dataset_reset

            station = dataset_reset(env, archive_profile(calibration, case))
            obs = env.unwrapped.get_obs()
            capture(obs, out / "station_rgbd.npz")
        records={}
        for label,cam in (("head","left_base_camera_link"),("wrist","fetch_hand")):
            data=obs["sensor_data"][cam]
            depth=np.asarray(data["depth"]).squeeze()
            rgb=np.asarray(data["rgb"]).squeeze()
            count=int((np.isfinite(depth) & (depth>0)).sum())
            if count<100 or float(rgb.std())<.01:
                raise RuntimeError(f"blank shelf camera: {cam}")
            records[label]={"camera":cam,"valid_depth_pixels":count,"shape":list(depth.shape)}
        receipt=dict(stage="original_shelf_camera_readback",case=case,observations=records,renderer=backend,
                     dataset_station=station,
                     controls_issued=0,does_not_verify_arrival_or_physical_recovery=True)
        (out/"camera_readback.json").write_text(json.dumps(receipt,indent=2)+chr(10))
        print(json.dumps(receipt),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path)
    p.add_argument("--case",choices=("cola","CherrySodaCan"))
    p.add_argument("--out",type=Path)
    p.add_argument("--calibration",type=Path)
    p.add_argument("--render-backend",default="cpu",choices=("cpu","cuda:0","cuda:1"))
    a=p.parse_args()
    renderer_probe(a.render_backend)
    if a.assets is not None:
        if a.case is None or a.out is None:p.error("asset testing requires --case and --out")
        calibration = a.calibration.resolve(strict=True) if a.calibration else None
        with gpu_render_cpu_readback():
            scene_probe(a.assets.resolve(strict=True),a.case,a.out.resolve(),a.render_backend,calibration)


if __name__=="__main__":
    main()
