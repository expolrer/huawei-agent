"""Preflight a stationary close window in a replay-verified successor episode."""

import argparse
import json
from pathlib import Path

import numpy as np

from depth_grasp_early_close import EARLY_TICKS, intervention_window
from depth_grasp_target_anchor import digest, load
from verify_depth_grasp_lane_evidence import rotation_deg


def stationary_close_window(state, action, phase, trace):
    state,action,phase=map(np.asarray,(state,action,phase))
    n=len(trace)
    if (state.shape!=(n,8) or action.shape!=state.shape or phase.shape!=(n,)
            or not np.isfinite(state).all() or not np.isfinite(action).all()
            or [step["step"] for step in trace]!=list(range(1,n+1))):
        raise ValueError("Expected complete synchronized successor evidence")
    onset=np.flatnonzero(phase==1)
    if not len(onset):
        raise ValueError("Successor recording has no explicit close phase")
    end=int(onset[0])
    start=end-EARLY_TICKS
    if start<12 or not np.allclose(state[1:,:7],[f["measured_arm"] for f in trace[:-1]],rtol=0,atol=1.e-6):
        raise ValueError("Close window does not have aligned preceding physical observations")
    # An observation for action index t contains the state after trace step t.
    window=trace[start-1:end]
    if any(not f["event"] or not f["completed_guard_step"] or f["contacts"]
           or f["event"]["held"] or f["event"]["target_neighbor_contact"] for f in window):
        raise ValueError("Candidate window already held or contacted an unpicked object")
    reference=window[-1]
    def excursion(key):
        x=np.asarray([f[key] for f in window],dtype=float)
        return float(np.linalg.norm(x-x[-1],axis=1).max())
    evidence=dict(requires_physical_replay=True,hypothetical_close_frame=start,recorded_close_frame=end,
                  tcp_displacement_m=excursion("measured_tcp_xyz"),
                  tcp_turn_deg=max(rotation_deg(reference["measured_tcp_quat"],f["measured_tcp_quat"]) for f in window),
                  target_displacement_m=excursion("target_xyz"),
                  max_arm_delta_rad=float(np.abs(state[start:end+1,:7]-state[end,:7]).max()))
    _,_,trial=intervention_window(evidence,phase,action)
    return dict(evidence,planned_mutation_frames=len(trial))


def audit(rebuilt, view):
    from capture_depth_grasp_next_rows import read_view

    rows,view_digest=read_view(rebuilt,view)
    protocol=load(view/"protocol.json")
    original={w["second_actor"]:w for w in protocol["candidates"]}
    result=[]
    for r in rows:
        j=r["job"]
        if j["row"]!=2:
            continue
        context=original[j["actor"]]
        folder=view/f"level_{j['level']}_column_{j['column']:02d}"
        row=load(folder/"lane.json")["rows"][1]
        source=Path(r["file"])
        path=folder/row["trace"]
        if (row["actor"]!=j["actor"] or row["initial_fingerprint"]!=context["second_initial_fingerprint"]
                or digest(source)!=r["sha256"]):
            raise ValueError("Closure candidate has a different post-retirement identity")
        steps=load(path)["steps"]
        try:
            with np.load(source,allow_pickle=False) as z:
                evidence=stationary_close_window(z["state"],z["action"],z["phase"],steps)
        except ValueError as exc:
            result.append(dict(actor=j["actor"],sku=j["sku"],level=j["level"],column=j["column"],row=2,
                               status="not_admissible",reason=str(exc)))
            continue
        result.append(dict(actor=j["actor"],sku=j["sku"],level=j["level"],column=j["column"],row=2,
                           status="requires_physical_recheck",source_episode_sha256=r["sha256"],
                           source_trace_sha256=digest(path),first_context_sha256=context["first_trace_sha256"],
                           **evidence))
    return dict(training_view_sha256=view_digest,results=result,training_records_written=0,
                simulator_actions_executed=0,physically_certified=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuilt",type=Path,required=True)
    p.add_argument("--view",type=Path,required=True)
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
