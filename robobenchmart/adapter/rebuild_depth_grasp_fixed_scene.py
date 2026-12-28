"""Re-record verified lanes in one corrected collision scene and fit an isolated candidate."""

import argparse
import json
from pathlib import Path
import signal

import numpy as np

import collect_depth_grasp_pilot as sim
import evaluate_depth_grasp_sequence as sequence
from collect_depth_grasp_uninterrupted import capture_lanes
from depth_grasp_contract import save_json
from depth_grasp_support_geometry import same_mass_properties
from depth_grasp_trajectory_bc import fit_cohort
from diagnose_depth_grasp_bottle_foot import collision_overrides, physical_attributes, snapshot
from evaluate_depth_grasp_dit import build_manifest
from train_depth_grasp_phase_bc import digest, read_cohort
from verify_depth_grasp_lane_evidence import corrected_scene_training_gate, select_capture_lanes, summarize, verify_pass


def load(path):
    return json.loads(path.read_text())


def verified_corrections(evidence, scene_root, scene_sha, jobs, tuck_id):
    protocol=load(evidence/"protocol.json")
    outcomes=load(evidence/"summary.json")
    finished=load(evidence/"finished.json")
    if (protocol["protocol"]!="separate_flat_support_collider_control_v1" or
            protocol["source_scene_sha256"]!=scene_sha or protocol["tuck_training_id"]!=tuck_id or
            not all(protocol.get(k) for k in ("no_actor_pinning","original_visuals","preserve_mass_inertia_centre",
                                               "station_frozen_before_first_pick")) or
            finished["lanes"]!=len(outcomes) or len(outcomes)!=len(protocol["lanes"])):
        raise ValueError("Require complete, matching corrected-scene proof")
    limits=dict(maximum_future_translation_m=sequence.MAX_FUTURE_SHIFT_M,
                maximum_future_rotation_deg=sequence.MAX_FUTURE_ROTATION_DEG,
                maximum_base_rotation_deg=sequence.MAX_BASE_ROTATION_DEG)
    geometry={m["sku"]:m for m in protocol["geometry"]}
    corrected={}
    for lane,row in zip(protocol["lanes"],outcomes,strict=True):
        sku=lane[0]["sku"]
        if sku!=row["sku"] or any(jobs.get(j["actor"])!=j for j in lane):
            raise ValueError("Corrected-scene proof changed the original actor identities")
        if not row["completed_without_prior_row_disturbance"]:
            continue
        verify_pass(evidence,lane,row,limits)
        # Asset names are fixed by original manifest identities, not the evidence file paths.
        if Path(sku).name!=sku or not sku.isalnum():
            raise ValueError("Invalid corrected asset name")
        original=(scene_root/"scene/bottles"/(sku+".glb")).resolve(strict=True)
        fixed=(evidence/"collision"/(sku+".obj")).resolve(strict=True)
        if (digest(original),digest(fixed))!=(geometry[sku]["visual_sha256"],geometry[sku]["collider_sha256"]):
            raise ValueError(f"Changed collider/visual source for {sku}")
        corrected[sku]=(original,fixed,lane)
    if finished["complete"]!=len(corrected):
        raise ValueError("Corrected lane count differs from terminal evidence")
    return corrected


def main(run, baseline, first_support, catalog_support, output):
    data=run/"verified_pilot50/verified_episodes"
    original_train, val=read_cohort(data)
    base_protocol=load(baseline/"protocol.json")
    coverage=summarize(baseline)
    if not coverage["terminal"] or base_protocol["protocol"]!="sim_no_reset_common_station_collection_v1":
        raise ValueError("Require the complete fixed-station baseline")
    scene_root=Path(sim.SCENE_ROOT)
    scene_file=scene_root/"manifest.json"
    scene=load(scene_file)
    scene_sha=digest(scene_file)
    jobs={j["actor"]:j for j in build_manifest(scene)["jobs"] if not any(j["errors"])}
    tuck_id,tucked=sequence.training_tuck(data,[r for r in original_train if r["job"]["id"] not in {7,11,15,31,33}])
    if tuck_id!=base_protocol["tuck_training_id"]:
        raise ValueError("Different original retracted pose reference")
    support={}
    for proof in (first_support,catalog_support):
        group=verified_corrections(proof,scene_root,scene_sha,jobs,tuck_id)
        if group.keys()&support.keys():
            raise ValueError("Duplicate corrected asset identity")
        support.update(group)
    if not support:
        raise ValueError("There are no independently verified corrections")
    base_lanes, excluded=select_capture_lanes(base_protocol,coverage,val)
    forbidden=set(excluded)
    selected={(l[0]["level"],l[0]["column"]):l for l in base_lanes}
    for _,_,lane in support.values():
        key=lane[0]["level"],lane[0]["column"]
        if key not in forbidden:
            selected[key]=lane
    if any(jobs.get(j["actor"])!=j for lane in selected.values() for j in lane):
        raise ValueError("Combined scene differs from original nominal jobs")
    lanes=[selected[k] for k in sorted(selected)]
    output.mkdir()
    collection=output/"collection"
    collection.mkdir()
    assets={src:fixed for src,fixed,_ in support.values()}
    save_json(collection/"protocol.json",dict(protocol="combined_fixed_station_capture_v1",lanes=lanes,
        excluded_validation_columns=excluded,source_scene_sha256=scene_sha,
        baseline_sha256=digest(baseline/"summary.json"),previous_proofs={str(p):digest(p/"summary.json")
            for p in (first_support,catalog_support)},split_sha256=digest(data/"progress.json"),
        assets={sku:dict(path=str(fixed),sha256=digest(fixed),visual_sha256=digest(src))
                for sku,(src,fixed,_) in support.items()},tuck_id=tuck_id,seed=20261115,
        original_visuals=True,no_legacy_training_rows=True,no_placement=True,no_automatic_promotion=True))
    sim.initialize_sim()
    signal.signal(signal.SIGALRM,sim.planning_timeout)
    ref=sim.reconstruct_reference()
    props,orig_views={},{}
    with sim.extended_lift():
        env=sim.get_env(scene_root/"scene")
        try:
            for lane in lanes:
                sim.mplib.set_global_seed(20261115)
                orig_views[lane[0]["sku"]]=snapshot(env,lane,ref,scene,tucked)
            products=env.unwrapped.actors["products"]
            for src,_,lane in support.values():
                mass=physical_attributes(products[lane[0]["actor"]])
                if any(not same_mass_properties(mass,physical_attributes(products[j["actor"]])) for j in lane[1:]):
                    raise ValueError("Mass properties not shared across an authored lane")
                props[src]=mass
        finally:
            env.close()
        with collision_overrides(assets,props):
            env=sim.get_env(scene_root/"scene")
            try:
                checks={}
                for lane in lanes:
                    sku=lane[0]["sku"]
                    before,old=orig_views[sku]
                    sim.mplib.set_global_seed(20261115)
                    after,new=snapshot(env,lane,ref,scene,tucked)
                    equal={k:float(np.mean(before[k]==v)) for k,v in after.items()}
                    same=old.keys()==new.keys() and all(np.array_equal(a,b) for k in old for a,b in zip(old[k],new[k]))
                    checks[sku]=dict(same_initial_poses=same,image_match=equal)
                    save_json(collection/"reconstruction_check.json",checks)
                    if not same or min(equal.values())<.999:
                        raise ValueError(f"Combined scene did not preserve the appearance and poses for {sku}")
            finally:
                env.close()
            results=capture_lanes(collection,lanes,scene_root,scene,tucked,ref=ref,lift_already_extended=True)

    records=[]
    for lane,row in zip(lanes,results,strict=True):
        if not row["passed"]:
            continue
        folder=collection/f"level_{row['level']}_column_{row['column']:02d}"
        saved=load(folder/"lane.json")
        if len(row["verified_rows"])!=3 or len(saved["rows"])!=3:
            raise ValueError("An accepted lane is missing an independent replay")
        for j,pick,verified in zip(lane,saved["rows"],row["verified_rows"],strict=True):
            rec=pick["recording"]
            file=folder/"episodes"/rec["file"]
            if (verified["actor"]!=j["actor"] or rec["sha256"]!=verified["sha256"] or
                    rec["sha256"]!=digest(file) or rec["frames"]!=verified["frames"]):
                raise ValueError("Verified recording changed before fitting")
            records.append(dict(rec,file=str(file),job=dict(j,id=10000+j["id"],split="train")))
    eligible,accepted_lanes,layers=corrected_scene_training_gate(records,excluded)
    save_json(output/"training_manifest.json",dict(eligible=eligible,accepted_lanes=accepted_lanes,
        layer_coverage=layers,examples=records,validation_used_for_fit=False,
        validation_metrics_are_archived_state_diagnostic_only=True,architecture="one_shot_phase_trajectory",
        capture_protocol_sha256=digest(collection/"protocol.json")))
    if eligible:
        fit_cohort(data,output/"model",records,val,dict(
            corrected_scene_collection_sha256=digest(collection/"protocol.json"),
            replay_summary_sha256=digest(collection/"summary.json"),
            validation_metrics_are_archived_state_diagnostic_only=True))
    save_json(output/"finished.json",dict(accepted_lanes=accepted_lanes,fitted=eligible,
        validation_not_used_for_fit=True,not_promoted=True))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for argument in ("run","baseline","first-support","catalog-support","output"):
        p.add_argument(f"--{argument}",type=Path,required=True)
    main(**vars(p.parse_args()))
