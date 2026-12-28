"""Index causally aligned, recorded open and first-close labels, not post-close frames."""
import argparse
from pathlib import Path

import numpy as np

from audit_depth_grasp_frontlock import sha
from audit_depth_grasp_frontlock_cohort import read, write
from depth_grasp_contract import EXECUTION_CHUNK
from score_depth_grasp_frontlock_stock import verify_steps


def close_samples(data, steps):
    verify_steps(data,steps)
    action = data["action"]
    stamps = data["stamp_s"]
    phase = data["phase"]
    if (len(stamps)!=len(action) or not np.allclose(np.diff(stamps),.05,atol=1e-5)
            or not np.isfinite(action).all() or not np.isfinite(data["state"]).all()):
        raise ValueError("Missing synchronized finite observation and action")
    closed = np.flatnonzero(action[:,7]<-.5)
    if not len(closed):
        raise ValueError("No recorded first strong command")
    t = int(closed[0])
    n = EXECUTION_CHUNK
    if (t<=n or t+1>=len(action) or phase[t]!=1 or np.any(phase[:t]!=0)
            or np.any(action[t-n:t,7]<=0)):
        raise ValueError("No complete open-to-first-close boundary")
    previous = steps[t-n-1:t]
    if any(not r["completed_guard_step"] or r["contacts"] or not r["event"]
           or r["event"]["held"] or r["event"]["target_neighbor_contact"] for r in previous):
        raise ValueError("A positive input must be before contact/hold and on a guarded path")
    first = steps[t]
    if (not first["completed_guard_step"] or first["contacts"] or not first["event"]
            or first["event"]["target_neighbor_contact"]):
        raise ValueError("Unverified first-close command")
    samples = []
    for i in range(t-n,t+1):
        before = steps[i-1]
        samples.append(dict(frame=i,after_feedback_step=before["step"],command_step=steps[i]["step"],
                            label="expert_initiates_close" if i==t else "expert_keeps_open",
                            single_finger_m=float(data["state"][i,7]),
                            target_relative_tcp_m=(np.asarray(before["measured_tcp_xyz"])-
                                                   before["target_xyz"]).tolist()))
    return dict(first_close_frame=t,observations=samples,
                diagnostic_post_command_finger_m=float(data["state"][t+1,7]),
                post_command_already_holding=bool(first["event"]["held"]))


def run(folder,old,out):
    manifest = folder/"training_manifest.json"
    protocol = folder/"capture_protocol.json"
    train = read(manifest)
    sealed = read(protocol)
    if (sha(manifest)!="6ad4ccd6c3fc02dce6d796dae836abe729a89bdfbf82aebcc06d07dec839edd6"
            or sha(protocol)!=train["capture_protocol_sha256"]):
        raise ValueError("Incorrect original training recordings")
    heldout = {tuple(x) for x in sealed["excluded_validation_columns"]}
    results = []
    for row in train["examples"]:
        j = row["job"]
        if j["row"]!=1:
            continue
        key = j["level"],j["column"]
        if j["split"]!="train" or key in heldout:
            raise ValueError("Invalid train-only scope")
        lane = f"level_{key[0]}_column_{key[1]:02d}"
        lane_path = folder/(lane+".json")
        trace_path = folder/(lane+"_row_1_trace.json")
        replay = read(lane_path)
        exact = replay["rows"][0]
        paths = [p for root in (folder,old) if (p:=root/Path(row["file"]).name).is_file()]
        if (len(paths)!=1 or sha(paths[0])!=row["sha256"] or exact["recording"]["sha256"]!=row["sha256"]
                or replay["sku"]!=j["sku"] or exact["actor"]!=j["actor"] or not exact["held_clear"]):
            raise ValueError("Recording does not match the archived expert trajectory")
        with np.load(paths[0],allow_pickle=False) as data:
            report = close_samples(data,read(trace_path)["steps"])
        results.append(dict(lane=lane,sku=j["sku"],episode_sha256=row["sha256"],trace_sha256=sha(trace_path),
                            lane_sha256=sha(lane_path),**report))
    if len(results)!=13 or len({r["lane"] for r in results})!=13:
        raise ValueError("Incomplete clean first-row cohort")
    write(out,dict(protocol="causal_teacher_first_close_index_v1",driver_sha256=sha(Path(__file__)),
                   manifest_sha256=sha(manifest),new_training_episodes=0,commands_sent=0,
                   scope="Existing expert timing labels only. Open labels do not certify that earlier closure is unsafe.",
                   rows=results))
    print(len(results),"first-close observations and",len(results)*EXECUTION_CHUNK,"prior open observations")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","old","out"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
