"""Re-record a known motion against a locked cohort job; never copy probe observations."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import SCENE_ROOT, save_json


def matching_job(a,b):
    return all(a[key]==b[key] for key in ("actor","id","seed","errors","level","column","row","geometry"))


def replay(env,ref,scene,job,probe,output):
    expected=probe["job"]
    if probe["status"]!="accepted" or not matching_job(expected,job):
        raise ValueError("Probe was not accepted for the identical target and errors")
    actions=probe["arrays"]["action"]
    phases=probe["arrays"]["phase"]
    if (len(actions)!=probe["frames"] or actions.shape!=(len(phases),8) or
        not np.isfinite(actions).all() or set(phases)!={0,1,2,3} or np.any(np.diff(phases.astype(int))<0)):
        raise ValueError("Malformed reference grasp and exit actions")
    obs,target,shelf,slot,body_target,arrival=sim.prepare_exposed_slot(env,job,ref,scene)
    base=np.asarray(arrival["realized_base_in_shelf"])
    lift=arrival["realized_initial_lift_m"]
    expected_base=np.asarray(probe["realized_base_in_shelf"])
    if np.max(np.abs(base-expected_base))>.002 or abs(lift-probe["realized_initial_lift_m"])>.001:
        raise sim.Rejected("Replayed setup did not reproduce the probe arrival pose")
    with sim.Capture(env,obs,target,shelf,slot,body_target=body_target) as cap:
        cap.register_rear(job)
        for i,(a,phase) in enumerate(zip(actions,phases)):
            # Confirm trajectory tracking independently of the collision and hold gates.
            state=sim.collect.arm_state(cap.unwrapped,cap.joint_names)
            if np.max(np.abs(state[:7]-probe["arrays"]["state"][i,:7]))>.03:
                raise sim.Rejected(f"Replay deviated from recorded arm state at step {i}")
            cap.phase=int(phase)
            cap.tick(a[:7],a[7])
        if not np.array_equal(np.asarray(cap.frames["action"]),actions):
            raise sim.Rejected("Re-executed actions differed from the reference")
        result=sim.persist(cap,job,output)
    result.update(arrival,replay_source_sha256=probe["source_sha256"])
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort",type=Path,required=True)
    ap.add_argument("--probe",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--ids",nargs="+",type=int,required=True)
    args=ap.parse_args()
    gpu=os.environ.get("CUDA_VISIBLE_DEVICES","")
    if not gpu.isdecimal():
        raise ValueError("Select one physical CUDA GPU")
    with (sim.ROOT/"data/after_contact_collection.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        busy=subprocess.check_output(["nvidia-smi","-i",gpu,"--query-compute-apps=pid",
                                      "--format=csv,noheader"],text=True).strip()
        if busy or shutil.disk_usage(sim.ROOT).free<8*1024**3:
            raise RuntimeError("GPU or storage unavailable")
        planned=json.loads((args.cohort/"plan.json").read_text())
        by_id={j["id"]:j for j in planned}
        if len(by_id)!=50 or len(planned)!=50 or len(set(args.ids))!=len(args.ids):
            raise ValueError("Expected a fixed cohort of 50 and unique replay IDs")
        probes={p["job"]["id"]:p for p in json.loads((args.probe/"progress.json").read_text())
                if p["status"]=="accepted"}
        args.output.mkdir(parents=True,exist_ok=False)
        save_json(args.output/"plan.json",[by_id[i] for i in args.ids])
        sim.initialize_sim()
        scene_root=Path(SCENE_ROOT)
        scene=json.loads((scene_root/"manifest.json").read_text())
        ref=sim.reconstruct_reference()
        results=[]
        with sim.extended_lift():
            env=sim.get_env(scene_root/"scene")
            try:
                for i in args.ids:
                    job=by_id[i]
                    record=dict(job=job,status="rejected")
                    try:
                        source=probes[i]
                        path=args.probe/source["file"]
                        with np.load(path,allow_pickle=False) as f:
                            arrays={k:f[k] for k in ("action","phase","state")}
                        data=dict(source,arrays=arrays,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                        record.update(replay(env,ref,scene,job,data,args.output),status="accepted")
                    except (KeyError,ValueError) as e:
                        record["error"]=str(e)
                    results.append(record)
                    save_json(args.output/"progress.json",results)
                    print("RESULT",i,record["status"],record.get("error",record.get("file")),flush=True)
            finally:
                env.close()


if __name__=="__main__":
    main()
