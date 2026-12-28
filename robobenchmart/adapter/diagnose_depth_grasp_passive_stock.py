"""Reproduce first-pick stock disturbances and compare to time-matched stationary controls."""

import argparse
from pathlib import Path
import signal

import numpy as np

import collect_depth_grasp_pilot as sim
import evaluate_depth_grasp_sequence as sequence
from depth_grasp_contract import save_json
from depth_grasp_support_geometry import same_mass_properties
from diagnose_depth_grasp_bottle_foot import collision_overrides, physical_attributes, snapshot
from evaluate_depth_grasp_dit import build_manifest
from evaluate_depth_grasp_rebuilt_scene import roster
from rebuild_depth_grasp_fixed_scene import load
from train_depth_grasp_phase_bc import digest, read_cohort
from verify_depth_grasp_lane_evidence import paired_stock_differential, verify_pass


def sample_stock(future):
    return {n:sequence.actor_pose(future.objects[n]) for n in future.pending}


def trial(env,lane,ref,scene,tucked,recorded,*,idle=False):
    targets,origin,_=sequence.prepare_collection_sequence(env,lane[0],ref,scene,tucked,True)
    targets=sequence.await_stable_stock(env,lane,targets,origin,{})
    obs,target,shelf,slot,body,_,job=targets
    future=sequence.FutureRows(env.unwrapped.actors["products"],lane)
    fingerprint=sequence.pick_start_fingerprint(env,targets,future,lane)
    future.watch_after(lane,0)
    trace=[]
    contacts=sequence.StockContacts(future)
    ambient_first=None

    class ProbeCapture(sim.Capture):
        def monitor(self):
            nonlocal ambient_first
            super().monitor()
            contacts.observe(self)
            trace.append(sample_stock(future))
            if not idle:
                future.check()
            else:
                future.check(enforce=False)
                if ambient_first is None and any(m>sequence.MAX_FUTURE_SHIFT_M or deg>sequence.MAX_FUTURE_ROTATION_DEG
                                                 for m,deg in future.peaks.values()):
                    ambient_first=len(trace)

    error=None
    max_arm_error=0.
    with ProbeCapture(env,obs,target,shelf,slot,retain_frames=False,body_target=body) as cap:
        cap.origin=origin.copy()
        cap.register_rear(job)
        stationary=sim.collect.arm_state(cap.unwrapped,cap.joint_names)
        grip=float(np.clip((stationary[7]-.02)/.03,-1.,1.))
        try:
            for i,f in enumerate(recorded,1):
                cap.phase=0 if idle else f["phase"]
                cap.strict_preparation=idle or i<=12
                cap.tick(stationary[:7] if idle else f["command_arm"],grip if idle else f["command_gripper"])
                if not idle:
                    q=sim.collect.arm_state(cap.unwrapped,cap.joint_names)[:7]
                    delta=float(np.max(np.abs(q-np.asarray(f["measured_arm"]))))
                    max_arm_error=max(max_arm_error,delta)
                    if delta>1e-5 or not f["completed_guard_step"]:
                        raise ValueError(f"Saved physical trajectory did not reproduce at step {i}")
        except sim.Rejected as exc:
            error=str(exc)
    return dict(initial=fingerprint,error=error,first_idle_absolute_limit=ambient_first,
                stock_peaks_m_deg=future.peaks,contacts=contacts.report(),max_replay_arm_error_rad=max_arm_error),trace


def fanta_depth_control(env,lane,ref,scene,tucked,validation,output):
    source=validation/"geometry/level_3_column_03.json"
    expected=load(source)
    prior=expected["rows"][0]
    history=load(source.parent/prior["trace"])["steps"]
    if (lane[0]["sku"]!="FantaSaborNaranja2L" or prior.get("error")!="exit clearance or final hold not verified" or
            len(history)<6 or not all(f.get("event") and f["event"]["held"] for f in history[-6:])):
        raise ValueError("Fanta probe requires the recorded held-but-not-clear failure")
    limits=dict(maximum_future_translation_m=sequence.MAX_FUTURE_SHIFT_M,
        maximum_future_rotation_deg=sequence.MAX_FUTURE_ROTATION_DEG,
        maximum_base_rotation_deg=sequence.MAX_BASE_ROTATION_DEG)
    output.mkdir()
    save_json(output/"protocol.json",dict(protocol="fanta_existing_depth_order_control_v1",lane=lane,
        source_sha256=digest(source),same_closing_criteria=True,no_fixture_change=True,**limits))
    original=sim.Capture
    trace=sequence.install_trace()
    results={}
    try:
        for mode,deep in (("as_recorded",False),("deep_first",True)):
            folder=output/mode
            folder.mkdir()
            sim.mplib.set_global_seed(20261115)
            one=sequence.run_lane(env,lane,ref,scene,None,tucked,folder/"lane.json",trace,430,True,.003,True,True,
                trace_stock_contacts=True,audit_starts=True,prefer_deeper_grasp=deep)
            passed=False
            if one["completed_without_prior_row_disturbance"]:
                one["verification"]=verify_pass(folder,lane,one,limits)
                save_json(folder/"lane.json",one)
                passed=True
            first=one["rows"][0] if one["rows"] else {}
            results[mode]=dict(verified_full_pass=passed,first_row_error=first.get("error"),
                matched_archive_start=(first.get("initial_fingerprint")==prior["initial_fingerprint"]),
                selection=first.get("grasp_selection",{}))
            save_json(output/"summary.json",results)
    finally:
        sim.Capture=original
    baseline,variant=results["as_recorded"],results["deep_first"]
    controlled=(baseline["matched_archive_start"] and variant["matched_archive_start"] and
                baseline["first_row_error"]==prior["error"] and
                variant["selection"].get("depth_ratio",-1.)>baseline["selection"].get("depth_ratio",0.))
    save_json(output/"finished.json",dict(**results,controlled=controlled,
        isolated_repair_confirmed=controlled and variant["verified_full_pass"],promoted=False))


def main(run,rebuilt,validation,output,fanta_probe=False):
    if load(validation/"finished.json")["columns"]!=36:
        raise ValueError("Need the complete fixed-roster evidence")
    proof_file=rebuilt/"collection/protocol.json"
    proof=load(proof_file)
    sim_root=Path(sim.SCENE_ROOT)
    scene=load(sim_root/"manifest.json")
    if (digest(sim_root/"manifest.json")!=proof["source_scene_sha256"] or
            digest(proof_file)!=load(validation/"protocol.json")["rebuilt_provenance_sha256"]):
        raise ValueError("Passive trial must use exactly the measured combined scene")
    data=run/"verified_pilot50/verified_episodes"
    train,_=read_cohort(data)
    tuck_id,tucked=sequence.training_tuck(data,[r for r in train if r["job"]["id"] not in {7,11,15,31,33}])
    if tuck_id!=proof["tuck_id"] or proof["seed"]!=20261115:
        raise ValueError("The measured fixed-station preparation does not match")
    lanes={l[0]["sku"]:l for l in roster(build_manifest(scene))}
    tested=[]
    artifacts={}
    geo=validation/"geometry"
    for row in load(validation/"summary.json"):
        if row["geometry_full_pass"]:
            continue
        name=geo/f"level_{row['level']}_column_{row['column']:02d}.json"
        lane=load(name)
        if not lane["rows"]:
            continue
        pick=lane["rows"][0]
        if pick["held_clear"] or not pick.get("error") or "Future row disturbed before its pick" not in pick["error"]:
            continue
        path=geo/pick["trace"]
        found=load(path)
        if any(found["stock_contacts"][q]!=0. for q in ("max_robot_stock_impulse_ns","max_robot_fixture_impulse_ns")):
            continue
        if found["preparation"] or not found["steps"] or found["steps"][-1]["phase"]!=0:
            continue
        tested.append(row["sku"])
        artifacts[row["sku"]]=(name,path)

    output.mkdir()
    save_json(output/"protocol.json",dict(protocol="paired_stationary_stock_diagnostic_v1",scope=tested,
        complete_scene_verified=False,preceding_pick_only=True,no_geometry_or_solver_change=True,
        includes_separate_fanta_depth_control=fanta_probe,
        source_protocol_sha256=digest(proof_file),trace_sha256={sku:digest(pair[1]) for sku,pair in artifacts.items()},
        original_guard_thresholds_preserved=True,does_not_modify_scores=True))
    if not tested and not fanta_probe:
        save_json(output/"finished.json",dict(cases=0,comparable=0))
        return
    src_to_fixed={}
    sku_source={}
    for sku,entry in proof["assets"].items():
        raw=(sim_root/"scene/bottles"/(sku+".glb")).resolve(strict=True)
        fixed=Path(entry["path"]).resolve(strict=True)
        if sku not in lanes or digest(raw)!=entry["visual_sha256"] or digest(fixed)!=entry["sha256"]:
            raise ValueError("Measured collision geometry changed")
        src_to_fixed[raw]=fixed
        sku_source[sku]=raw
    sim.initialize_sim()
    signal.signal(signal.SIGALRM,sim.planning_timeout)
    ref=sim.reconstruct_reference()
    rows=[]
    with sim.extended_lift():
        raw=sim.get_env(sim_root/"scene")
        try:
            sim.mplib.set_global_seed(20261115)
            snapshot(raw,lanes[tested[0] if tested else "FantaSaborNaranja2L"],ref,scene,tucked)
            objects=raw.unwrapped.actors["products"]
            mass={}
            for sku,path in sku_source.items():
                lane=lanes[sku]
                value=physical_attributes(objects[lane[0]["actor"]])
                if any(not same_mass_properties(value,physical_attributes(objects[j["actor"]])) for j in lane[1:]):
                    raise ValueError("Authored products have changed mass properties")
                mass[path]=value
        finally:
            raw.close()
        with collision_overrides(src_to_fixed,mass):
            env=sim.get_env(sim_root/"scene")
            try:
                for sku in tested:
                    source_lane,path=artifacts[sku]
                    frozen=load(path)
                    same=load(source_lane)["rows"][0]["initial_fingerprint"]
                    item=dict(sku=sku,comparable=False)
                    try:
                        sim.mplib.set_global_seed(20261115)
                        a,active=trial(env,lanes[sku],ref,scene,tucked,frozen["steps"])
                        sim.mplib.set_global_seed(20261115)
                        b,idle=trial(env,lanes[sku],ref,scene,tucked,frozen["steps"],idle=True)
                        item.update(active=a,idle=b,expected_initial_fingerprint=same)
                        if a["initial"]!=same or b["initial"]!=same:
                            raise ValueError("Saved and reconstructed camera/arm/stock states differ")
                        if (a["error"] is None or not a["error"].startswith("Future row disturbed before its pick") or
                                len(active)!=frozen["stock_contacts"]["total_substeps"] or b["error"] is not None):
                            raise ValueError("Saved motion-guard stop or the timed idle window did not reproduce")
                        if any(q["contacts"][k]!=0. for q in (a,b) for k in
                               ("max_robot_stock_impulse_ns","max_robot_fixture_impulse_ns")):
                            raise ValueError("Observed robot contact in the no-impulse comparison")
                        diff=paired_stock_differential(active,idle[:len(active)],sequence.MAX_FUTURE_SHIFT_M,
                                                       sequence.MAX_FUTURE_ROTATION_DEG)
                        ambient=b["first_idle_absolute_limit"]
                        ambient=ambient if ambient is not None and ambient<=len(active) else None
                        item.update(diff,comparable=True,idle_limit_inside_matched_window=ambient)
                    except (ValueError,sim.Rejected) as exc:
                        item["rejection"]=str(exc)
                    rows.append(item)
                    save_json(output/"summary.json",rows)
                if fanta_probe:
                    fanta_depth_control(env,lanes["FantaSaborNaranja2L"],ref,scene,tucked,validation,output/"fanta_depth_control")
            finally:
                env.close()
    save_json(output/"finished.json",dict(cases=len(rows),comparable=sum(r["comparable"] for r in rows)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("run","rebuilt","validation","output"):
        p.add_argument(f"--{arg}",type=Path,required=True)
    p.add_argument("--fanta-probe",action="store_true")
    main(**vars(p.parse_args()))
