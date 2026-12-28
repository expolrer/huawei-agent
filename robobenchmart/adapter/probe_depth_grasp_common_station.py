"""Certify the deep-row approach in sacrificial scenes, then run one real sequence."""

import argparse
import json
from pathlib import Path
import signal

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import save_json
from diagnose_depth_grasp_arrival import training_tuck
from diagnose_depth_grasp_drift import install_trace
from evaluate_depth_grasp_dit import build_manifest
from evaluate_depth_grasp_sequence import live_actors, next_plan, prepare_collection_sequence, run_lane
from train_depth_grasp_dit import preparation_exclusions
from train_depth_grasp_phase_bc import digest, read_cohort


STATIONS = ((0., .09, -.008, True), (0., .11, -.008, True),
            (0., .11, .008, True), (0., .13, .008, True))
ROLL_STATIONS=((0.,.07,-.008,True),(0.,.11,-.008,True))
FIXED_SEED = 20261115


def seed_planner():
    if hasattr(sim.mplib,"set_global_seed"):
        sim.mplib.set_global_seed(FIXED_SEED)


def probe(env,lane,ref,scene,tucked,station,audit,roll_rescue=False):
    actors, origin, setup = prepare_collection_sequence(env,lane[0],ref,scene,tucked,True,station)
    audit["setup"] = setup
    _,_,shelf,_,body,arrival,_ = actors
    b = env.unwrapped
    # Only this sacrificial scene exposes the last row directly. No such operation is used in run_lane.
    for row in lane[:-1]:
        item=b.actors["products"][row["actor"]]
        item.set_pose(sim.sapien.Pose(p=[18.+row["row"],18.,1.],q=item.pose.sp.q))
    exposed=live_actors(env,lane[-1],shelf,body,arrival)
    report=dict(learned_plans=[],geometry_plans=[],opening_check=None)
    audit["approach"] = report
    _,(_,_,goal,entry,insert),_=next_plan(env,exposed,None,origin,report,430,.003,roll_rescue)
    audit.update(certified_approach=True,grasp_target_world=goal.tolist(),entry_steps=len(entry),
                 insertion_steps=len(insert),insertion_commands_sent=0)


def main(run,audit,output,roll_rescue=False):
    data=run / "verified_pilot50/verified_episodes"
    train, holdout=read_cohort(data)
    bad=preparation_exclusions(data,audit,train)
    tuck_id,tucked=training_tuck(data,[r for r in train if r["job"]["id"] not in bad])
    coffee,=(r["job"] for r in holdout if r["job"]["id"]==17)
    scene_root=Path(sim.SCENE_ROOT)
    scene=json.loads((scene_root / "manifest.json").read_text())
    lane=sorted([j for j in build_manifest(scene)["jobs"] if not any(j["errors"]) and
                 (j["level"],j["column"])==(coffee["level"],coffee["column"])],key=lambda j:j["row"])
    if [j["row"] for j in lane]!=[1,2,3] or any(j["sku"]!=coffee["sku"] for j in lane):
        raise ValueError("Expected the original three-row coffee lane")
    output.mkdir()
    stations=ROLL_STATIONS if roll_rescue else STATIONS
    save_json(output / "protocol.json",dict(protocol="sacrificial_deep_reach_then_real_lane_v1",stations=stations,
        rolled_jaw_test=roll_rescue,
        lane=lane,tuck_episode=tuck_id,audit_sha256=digest(audit/"summary.json"),min_closing_clearance_m=.003,
        probe_never_executes_insertion=True,station_frozen_before_row1=True))
    trace=install_trace()
    sim.initialize_sim()
    signal.signal(signal.SIGALRM,sim.planning_timeout)
    ref=sim.reconstruct_reference()
    selected=None
    records=[]
    with sim.extended_lift():
        env=sim.get_env(scene_root / "scene")
        try:
            for station in stations:
                seed_planner()
                record=dict(station=station,certified_approach=False,insertion_commands_sent=0)
                try:
                    probe(env,lane,ref,scene,tucked,station,record,roll_rescue)
                except sim.Rejected as e:
                    record["error"]=str(e)
                records.append(record)
                save_json(output / "probe_results.json",records)
                print("STATION_PROBE",json.dumps(record),flush=True)
                if record["certified_approach"]:
                    selected=station
                    break
        finally:
            env.close()
        if selected is not None:
            env=sim.get_env(scene_root / "scene")
            try:
                seed_planner()
                result=run_lane(env,lane,ref,scene,None,tucked,output / "lane_00.json",trace,430,True,
                                .003,True,False,station=selected,roll_rescue=roll_rescue)
            finally:
                env.close()
            save_json(output / "summary.json",[result])
    save_json(output / "finished.json",dict(selected_station=selected,real_lane_executed=selected is not None,
        complete=bool(selected is not None and result["completed_without_prior_row_disturbance"])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("run","audit","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--roll-rescue",action="store_true")
    main(**vars(p.parse_args()))
