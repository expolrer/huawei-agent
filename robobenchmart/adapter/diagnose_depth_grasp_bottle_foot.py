"""Evaluate a separate, support-only collider correction on the blocked bottle lanes."""

import argparse
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import signal

import numpy as np
import trimesh

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import save_json
from depth_grasp_support_geometry import flatten_proxy_foot,same_mass_properties,support_followup_skus
from diagnose_depth_grasp_arrival import training_tuck
from diagnose_depth_grasp_drift import install_trace
from evaluate_depth_grasp_dit import build_manifest
from evaluate_depth_grasp_sequence import (MAX_BASE_ROTATION_DEG,MAX_FUTURE_ROTATION_DEG,MAX_FUTURE_SHIFT_M,
                                           actor_pose,prepare_collection_sequence,run_lane)
from train_depth_grasp_dit import preparation_exclusions
from train_depth_grasp_phase_bc import digest,read_cohort
from verify_depth_grasp_lane_evidence import verify_pass


COLUMNS=(1,2,3,5,6)


def dynamic_component(actor):
    single,=actor._objs
    entity=getattr(single,"entity",single)
    match,=(c for c in entity.components if isinstance(c,sim.sapien.physx.PhysxRigidDynamicComponent))
    return match


def physical_attributes(actor):
    body=dynamic_component(actor)
    centre=body.get_cmass_local_pose()
    return (float(body.get_mass()),np.asarray(body.get_inertia()).copy(),
            np.asarray(centre.p).copy(),np.asarray(centre.q).copy())


@contextmanager
def collision_overrides(assets,mass):
    asset=importlib.import_module("dsynth.assets.asset").Asset
    original=asset.ms_build_actor

    class BuilderProxy:
        def __init__(self,builder,old,new):
            self.builder,self.old,self.new=builder,old,new

        def __getattr__(self,key):
            return getattr(self.builder,key)

        def add_convex_collision_from_file(self,filename,**kwargs):
            if Path(filename).resolve()!=self.old:
                raise ValueError("Unexpected collision asset in controlled support override")
            return self.builder.add_convex_collision_from_file(filename=str(self.new),**kwargs)

    class SceneProxy:
        def __init__(self,scene,source,new):
            self.scene,self.source,self.new=scene,source,new

        def __getattr__(self,key):
            return getattr(self.scene,key)

        def create_actor_builder(self):
            return BuilderProxy(self.scene.create_actor_builder(),self.source,self.new)

    def build(self,obj_name,scene,*args,**kwargs):
        source=Path(self.asset_file_path).resolve()
        if source not in assets:
            return original(self,obj_name,scene,*args,**kwargs)
        if self.ms_is_nonconvex_collision or self.ms_is_static:
            raise ValueError("Support correction expects a dynamic convex product")
        actor=original(self,obj_name,SceneProxy(scene,source,assets[source]),*args,**kwargs)
        m,inertia,p,q=mass[source]
        component=dynamic_component(actor)
        component.set_mass(m)
        component.set_inertia(inertia)
        component.set_cmass_local_pose(sim.sapien.Pose(p=p,q=q))
        if not same_mass_properties(physical_attributes(actor),mass[source]):
            raise ValueError("Could not preserve original mass properties")
        return actor

    asset.ms_build_actor=build
    try:
        yield
    finally:
        asset.ms_build_actor=original


def snapshot(env,lane,ref,scene,tucked):
    prepare_collection_sequence(env,lane[0],ref,scene,tucked,True)
    b=env.unwrapped
    b.scene.update_render()
    obs=b.get_obs()["sensor_data"]
    views={f"{camera}:{key}":sim.collect.as_numpy(obs[camera][key]).copy()
           for camera in (sim.collect.HEAD_CAMERA,sim.collect.WRIST_CAMERA)
           for key in ("rgb","depth","segmentation")}
    poses={k:actor_pose(a) for k,a in b.actors["products"].items()}
    return views,poses


def read_json(path):
    return json.loads(path.read_text())


def main(run,audit,output,cpu_catalog=None,baseline=None,previous=None):
    data=run/"verified_pilot50/verified_episodes"
    training,_=read_cohort(data)
    excluded=preparation_exclusions(data,audit,training)
    tuck_id,tucked=training_tuck(data,[r for r in training if r["job"]["id"] not in excluded])
    root=Path(sim.SCENE_ROOT)
    scene=json.loads((root/"manifest.json").read_text())
    nominal=[j for j in build_manifest(scene)["jobs"] if not any(j["errors"])]
    extra=(cpu_catalog,baseline,previous)
    if any(extra) and not all(extra):
        raise ValueError("Catalog follow-up requires all three prior evidence directories")
    catalog_receipt=None
    if cpu_catalog:
        cpu=read_json(cpu_catalog/"summary.json")
        original=read_json(baseline/"summary.json")
        earlier=read_json(previous/"summary.json")
        if (len(cpu)!=31 or len(original)!=36 or len(earlier)!=len(COLUMNS) or
                read_json(cpu_catalog/"finished.json")["cases"]!=len(cpu) or
                read_json(baseline/"finished.json")["lanes"]!=len(original) or
                read_json(previous/"finished.json")["lanes"]!=len(earlier) or
                not any(r["completed_without_prior_row_disturbance"] for r in earlier)):
            raise ValueError("Catalog follow-up requires complete evidence and a physically recovered lane")
        proof=read_json(previous/"protocol.json")
        guard=dict(maximum_future_translation_m=MAX_FUTURE_SHIFT_M,
                   maximum_future_rotation_deg=MAX_FUTURE_ROTATION_DEG,maximum_base_rotation_deg=MAX_BASE_ROTATION_DEG)
        for lane, r in zip(proof["lanes"],earlier,strict=True):
            if r["completed_without_prior_row_disturbance"]:
                verify_pass(previous,lane,r,guard)
        selected=support_followup_skus(cpu,original,{r["sku"] for r in earlier})
        keys=sorted({(j["level"],j["column"]) for j in nominal if j["sku"] in selected})
        if len(keys)!=len(selected) or not keys:
            raise ValueError("No complete eligible follow-up roster")
        catalog_receipt={k:digest(d/"summary.json") for k,d in zip(("cpu","baseline","prior_physics"),extra)}
    else:
        keys=[(2,col) for col in COLUMNS]
    lanes=[[j for j in nominal if (j["level"],j["column"])==key] for key in keys]
    if any([j["row"] for j in lane]!=[1,2,3] for lane in lanes):
        raise ValueError("Incomplete bottle control scope")
    output.mkdir()
    (output/"collision").mkdir()
    assets,props,meters={},{},[]
    for lane in lanes:
        sku=lane[0]["sku"]
        source=(root/"scene"/"bottles"/(sku+".glb")).resolve(strict=True)
        mesh=trimesh.load(source,force="scene",process=False).to_geometry()
        points,info=flatten_proxy_foot(mesh.vertices)
        fixed=trimesh.Trimesh(vertices=points,faces=mesh.faces,process=False).convex_hull
        if not np.allclose(mesh.bounds,fixed.bounds,rtol=0.,atol=1e-7):
            raise ValueError("Corrected collider changed the bottle extents")
        dest=output/"collision"/(sku+".obj")
        fixed.export(dest)
        assets[source]=dest
        meters.append(dict(sku=sku,visual_sha256=digest(source),collider_sha256=digest(dest),**info))
    save_json(output/"protocol.json",dict(protocol="separate_flat_support_collider_control_v1",columns=keys,
        lanes=lanes,tuck_training_id=tuck_id,source_scene_sha256=digest(root/"manifest.json"),geometry=meters,
        catalog_summary_sha256=catalog_receipt,
        original_visuals=True,preserve_mass_inertia_centre=True,changes_only_authored_procedural_foot_rings=True,
        used_for_training=False,no_actor_pinning=True,station_frozen_before_first_pick=True))
    trace=install_trace()
    sim.initialize_sim()
    signal.signal(signal.SIGALRM,sim.planning_timeout)
    ref=sim.reconstruct_reference()
    results=[]
    with sim.extended_lift():
        env=sim.get_env(root/"scene")
        try:
            if hasattr(sim.mplib,"set_global_seed"):
                sim.mplib.set_global_seed(20261115)
            observed_lanes=lanes if catalog_receipt else lanes[-1:]
            starts={lane[0]["sku"]:snapshot(env,lane,ref,scene,tucked) for lane in observed_lanes}
            products=env.unwrapped.actors["products"]
            for lane in lanes:
                sku=lane[0]["sku"]
                mass=physical_attributes(products[lane[0]["actor"]])
                for job in lane[1:]:
                    if not same_mass_properties(mass,physical_attributes(products[job["actor"]])):
                        raise ValueError("Product rows do not share identical authored mass properties")
                props[(root/"scene"/"bottles"/(sku+".glb")).resolve()]=mass
        finally:
            env.close()
        with collision_overrides(assets,props):
            env=sim.get_env(root/"scene")
            try:
                if hasattr(sim.mplib,"set_global_seed"):
                    sim.mplib.set_global_seed(20261115)
                initial_checks={}
                for lane in observed_lanes:
                    sku=lane[0]["sku"]
                    before,initial=starts[sku]
                    after,corrected=snapshot(env,lane,ref,scene,tucked)
                    equal={k:float(np.mean(before[k]==v)) for k,v in after.items()}
                    same_poses=initial.keys()==corrected.keys() and all(
                        np.array_equal(a,b) for k in initial for a,b in zip(initial[k],corrected[k]))
                    initial_checks[sku]=dict(same_poses=same_poses,equal_pixel_fraction=equal,mass_properties_preserved=True)
                    save_json(output/"before_motion_observation_check.json",initial_checks if catalog_receipt else initial_checks[sku])
                    if not same_poses or min(equal.values())<.999:
                        raise ValueError("Corrected collider did not preserve the original visual starting scene: "+sku)
                for i,lane in enumerate(lanes):
                    if hasattr(sim.mplib,"set_global_seed"):
                        sim.mplib.set_global_seed(20261115)
                    row=run_lane(env,lane,ref,scene,None,tucked,output/f"lane_{i:02d}.json",trace,430,True,
                                 .003,True,True,trace_stock_contacts=True)
                    results.append(row)
                    save_json(output/"summary.json",results)
                    print("SUPPORT_LANE_RESULT",json.dumps(row),flush=True)
            finally:
                env.close()
    save_json(output/"finished.json",dict(lanes=len(results),complete=sum(
        r["completed_without_prior_row_disturbance"] for r in results)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("run","audit","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    for arg in ("cpu-catalog","baseline","previous"):
        p.add_argument("--"+arg,type=Path)
    main(**vars(p.parse_args()))
