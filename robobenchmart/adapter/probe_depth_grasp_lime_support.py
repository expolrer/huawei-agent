"""Try one measured stock-support regression repair without changing other shelf physics."""

import argparse
from pathlib import Path
import signal

import numpy as np
import trimesh

import collect_depth_grasp_pilot as sim
import evaluate_depth_grasp_sequence as sequence
from depth_grasp_contract import save_json
from depth_grasp_support_geometry import flatten_proxy_foot, same_mass_properties
from diagnose_depth_grasp_bottle_foot import collision_overrides, physical_attributes, snapshot
from evaluate_depth_grasp_dit import build_manifest
from evaluate_depth_grasp_rebuilt_scene import roster
from rebuild_depth_grasp_fixed_scene import load
from train_depth_grasp_phase_bc import digest, read_cohort
from verify_depth_grasp_lane_evidence import verify_pass


SKU="SparklingLime"


def main(run, rebuilt, validation, solver_probe, output):
    data=run/"verified_pilot50/verified_episodes"
    train,_=read_cohort(data)
    scene_root=Path(sim.SCENE_ROOT)
    scene_file=scene_root/"manifest.json"
    scene=load(scene_file)
    manifest=load(rebuilt/"collection/protocol.json")
    full=load(validation/"finished.json")
    prior=load(validation/"geometry/level_2_column_04.json")
    if (full["columns"]!=36 or prior["sku"]!=SKU or prior["rows"] or
            prior.get("error")!="Stock did not settle before the first pick" or
            manifest["source_scene_sha256"]!=digest(scene_file) or
            load(validation/"protocol.json")["rebuilt_provenance_sha256"]!=digest(rebuilt/"collection/protocol.json")):
        raise ValueError("No same-scene static stock regression to reproduce")
    cpu=next(x for x in load(solver_probe/"summary.json") if x["sku"]==SKU)
    if not (max(cpu["authored_support"]["max_tilt_deg"])>2. and max(cpu["adjusted_support"]["max_tilt_deg"])<.2):
        raise ValueError("Missing isolated support-collider evidence")
    queues=roster(build_manifest(scene))
    jobs={lane[0]["sku"]:lane for lane in queues}
    scope=jobs[SKU]
    source=lambda sku:(scene_root/"scene/bottles"/(sku+".glb")).resolve(strict=True)
    offsets={}
    for sku,shape in manifest["assets"].items():
        original=source(sku)
        corrected=Path(shape["path"]).resolve(strict=True)
        if digest(original)!=shape["visual_sha256"] or digest(corrected)!=shape["sha256"]:
            raise ValueError("Existing corrected asset changed")
        offsets[original]=corrected
    lime=source(SKU)
    if lime in offsets:
        raise ValueError("Lime support was already corrected in the control")
    original=trimesh.load(lime,force="scene",process=False).to_geometry()
    vertices,dimensions=flatten_proxy_foot(original.vertices)
    collider=trimesh.Trimesh(vertices=vertices,faces=original.faces,process=False).convex_hull
    if not np.allclose(collider.bounds,original.bounds,rtol=0,atol=1e-7):
        raise ValueError("Proposed support changed the outer geometry bounds")
    tuck_id,tucked=sequence.training_tuck(data,[r for r in train if r["job"]["id"] not in {7,11,15,31,33}])
    if tuck_id!=manifest["tuck_id"] or manifest["seed"]!=20261115:
        raise ValueError("Fixed-station control differs from earlier physical proof")
    output.mkdir()
    dest=output/"sparkling_lime_flat_support.obj"
    collider.export(dest)
    limits=dict(maximum_future_translation_m=sequence.MAX_FUTURE_SHIFT_M,
                maximum_future_rotation_deg=sequence.MAX_FUTURE_ROTATION_DEG,
                maximum_base_rotation_deg=sequence.MAX_BASE_ROTATION_DEG)
    save_json(output/"protocol.json",dict(protocol="combined_scene_lime_support_one_delta_v1",lane=scope,
        parent_scene_sha256=digest(rebuilt/"collection/protocol.json"),prior_regression_sha256=digest(
            validation/"geometry/level_2_column_04.json"),lime_collider_sha256=digest(dest),
        collider_dimensions=dimensions,stock_mass_unchanged=True,
        zero_gap=True,changes_solver_or_camera=False,promoted=False,**limits))

    sim.initialize_sim()
    signal.signal(signal.SIGALRM,sim.planning_timeout)
    ref=sim.reconstruct_reference()
    trace=sequence.install_trace()
    outcomes={}
    start_obs,start_poses=None,None
    with sim.extended_lift():
        env=sim.get_env(scene_root/"scene")
        try:
            sim.mplib.set_global_seed(20261115)
            snapshot(env,scope,ref,scene,tucked)
            actors=env.unwrapped.actors["products"]
            mass={}
            for sku,lane in jobs.items():
                if sku!=SKU and sku not in manifest["assets"]:
                    continue
                props=physical_attributes(actors[lane[0]["actor"]])
                if any(not same_mass_properties(props,physical_attributes(actors[j["actor"]])) for j in lane[1:]):
                    raise ValueError("The three authored rows differ in mass or inertia")
                mass[source(sku)]=props
        finally:
            env.close()
        for label,assets in (("control",offsets),("flat_lime",{**offsets,lime:dest})):
            folder=output/label
            folder.mkdir()
            with collision_overrides(assets,mass):
                env=sim.get_env(scene_root/"scene")
                try:
                    sim.mplib.set_global_seed(20261115)
                    current,poses=snapshot(env,scope,ref,scene,tucked)
                    if label=="control":
                        start_obs,start_poses=current,poses
                    else:
                        equal={k:float(np.mean(start_obs[k]==v)) for k,v in current.items()}
                        same=(start_poses.keys()==poses.keys() and all(
                            np.array_equal(a,b) for k in poses for a,b in zip(start_poses[k],poses[k])))
                        save_json(output/"initial_match.json",dict(pose_identical=same,views=equal))
                        if not same or min(equal.values())<.999:
                            raise ValueError("Single support change modified scene appearance or positions")
                    sim.mplib.set_global_seed(20261115)
                    run=sequence.run_lane(env,scope,ref,scene,None,tucked,folder/"lane.json",trace,430,
                        True,.003,True,True,trace_stock_contacts=True,audit_starts=True)
                    passed=False
                    if run["completed_without_prior_row_disturbance"]:
                        run["verification"]=verify_pass(folder,scope,run,limits)
                        save_json(folder/"lane.json",run)
                        passed=True
                    outcomes[label]=dict(passed=passed,prior_settle_regression_reproduced=(not run["rows"] and
                        run.get("error")=="Stock did not settle before the first pick"))
                    save_json(output/"summary.json",outcomes)
                finally:
                    env.close()
    save_json(output/"finished.json",dict(**outcomes,
        isolated_repair_confirmed=outcomes["control"]["prior_settle_regression_reproduced"] and outcomes["flat_lime"]["passed"],
        promoted=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for argument in ("run","rebuilt","validation","solver-probe","output"):
        p.add_argument(f"--{argument}",required=True,type=Path)
    main(**vars(p.parse_args()))
