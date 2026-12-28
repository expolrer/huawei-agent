"""Record and independently verify expert rows from an actual policy retirement."""

from pathlib import Path
import shutil

import numpy as np

from align_depth_grasp_opening import OPENING_STEPS, prepend_opening
from assemble_depth_grasp_cohort import validate_episode
from depth_grasp_contract import save_json
from depth_grasp_next_row_context import ContextMismatch, PROTOCOL, review
from depth_grasp_target_anchor import digest, load
from verify_depth_grasp_lane_evidence import inspect_held_prefix


EPISODE_OFFSET = 40000
VIEW = "verified_post_retirement_expert_rows_v1"
BUNDLE = "verified_post_retirement_expert_bundle_v1"
LIMIT_KEYS = ("maximum_future_translation_m", "maximum_future_rotation_deg", "maximum_base_rotation_deg")


def directory_for(root, job):
    return root / f"level_{job['level']}_column_{job['column']:02d}"


def verify_recorded_successor(previous, start_arm, history, data, row):
    """Bind pre-command observations and labels to the uninterrupted physical trace."""
    opening=history["preparation"]
    timeline=opening+history["steps"]
    if (row not in (2,3) or len(opening)!=(OPENING_STEPS if row==3 else 0)
            or history.get("between_pick_transition") or not timeline or not previous["steps"]):
        raise ValueError("Unexpected intervention or missing expert successor trace")

    def measured(f):
        return [*f["measured_arm"],f["measured_gripper"]]

    final=np.asarray(measured(previous["steps"][-1]),dtype=float)
    begin=np.asarray(start_arm,dtype=float)
    if final.shape!=(8,) or not np.isfinite(final).all() or not np.array_equal(final,begin):
        raise ValueError("The successor did not inherit the previous measured exit state")

    state,action,phase=(data[k] for k in ("state","action","phase"))
    expected_state=np.asarray([begin.tolist()]+[measured(f) for f in timeline[:-1]],dtype=state.dtype)
    expected_action=np.asarray([[*f["command_arm"],f["command_gripper"]] for f in timeline],dtype=action.dtype)
    if (not np.array_equal(state,expected_state) or not np.array_equal(action,expected_action)
            or not np.array_equal(phase,[f["phase"] for f in timeline])):
        raise ValueError("Successor training frames do not match the synchronized physical trace")


def certify(directory, lane, rules, candidate, capture, replay, opening):
    if (len(capture["rows"])!=3 or capture["reset_after_start"] or len(replay["rows"])!=3
            or replay["independent_first_pick_context"]!=dict(
                steps=len(candidate["expected_frames"]),trainable=False,trace_sha256=candidate["first_trace_sha256"])
            or replay["independent_second_entry"]!=candidate["second_initial_fingerprint"]):
        raise ValueError("Independent replay has no intact post-retirement context")
    first=capture["rows"][0]
    if not first.get("context_only") or first.get("recording") or not replay["rows"][0].get("context_only"):
        raise ValueError("Original first pick must never be a training label")
    if any(Path(r["trace"]).name!=r["trace"] for r in capture["rows"]):
        raise ValueError("Post-retirement trace must belong to its capture")
    first_trace=load(directory/first["trace"])
    if (first_trace["steps"]!=candidate["expected_frames"] or first_trace["preparation"]
            or first_trace["between_pick_transition"] or first["initial_fingerprint"]!=candidate["initial_fingerprint"]
            or capture["rows"][1]["initial_fingerprint"]!=candidate["second_initial_fingerprint"]):
        raise ValueError("Captured rollout did not use the verified retirement and second-row context")
    if (inspect_held_prefix(directory,lane,capture,rules)["physical_held_exits"]!=3
            or not capture["completed_without_prior_row_disturbance"]):
        raise ValueError("The entire post-retirement suffix must physically exit")
    results=[]
    episodes=(directory/"episodes").resolve()
    previous=first_trace
    for job, row, checked in zip(lane[1:],capture["rows"][1:],replay["rows"][1:],strict=True):
        if job["actor"]!=checked["actor"] or job["row"]!=checked["row"]:
            raise ValueError("Independent suffix replay changed the chosen instance")
        history=load(directory/row["trace"])
        if any(z["phase"]>=2 and z["command_gripper"]>-.99 for z in history["steps"]):
            raise ValueError("Expert withdrawal must remain fully closed")
        record=row["recording"]
        if record["sha256"]!=checked["sha256"] or record["frames"]!=checked["frames"]:
            raise ValueError("Captured expert data does not match the independent replay")
        selected=record if job["row"]==2 else opening
        p=(episodes/selected["file"]).resolve(strict=True)
        if not p.is_relative_to(episodes) or digest(p)!=selected["sha256"]:
            raise ValueError("Expert suffix bytes changed or escaped the capture")
        if job["row"]==3 and (selected["base_sha256"]!=checked["sha256"]
                or selected["frames"]!=checked["frames"]+OPENING_STEPS):
            raise ValueError("Third-row opening has not been independently reconstructed")
        result=dict(record,file=str(p),sha256=selected["sha256"],frames=selected["frames"],
                    source_job_id=job["id"],job=dict(job,id=job["id"]+EPISODE_OFFSET,split="train"))
        validate_episode(result,p)
        with np.load(p,allow_pickle=False) as data:
            verify_recorded_successor(previous,row["initial_fingerprint"]["arm"],history,data,job["row"])
        results.append(result)
        previous=history
    return results


def capture(make_env, lanes, ref, scene, tucked, output, selected, seed, rules):
    import collect_depth_grasp_pilot as sim
    import evaluate_depth_grasp_sequence as sequence
    from collect_depth_grasp_uninterrupted import replay

    by_actor={lane[0]["actor"]:lane for lane in lanes}
    summary=[]
    for candidate in selected:
        if shutil.disk_usage(output).free<12*1024**3:
            raise OSError("Dedicated capture disk reserve exhausted")
        lane=by_actor[candidate["actor"]]
        directory=directory_for(output,lane[0])
        (directory/"episodes").mkdir(parents=True)
        opening={}
        evidence=dict(actor=candidate["actor"],accepted=False,replay={})

        def on_opening(job, record, frames, observed):
            if job!=lane[2] or opening:
                raise ValueError("Unexpected opening record in the independent replay")
            arrays=prepend_opening(frames,observed,record["control_hz"])
            path=directory/"episodes"/"third_row_opening_verified.npz"
            with path.open("xb") as f:
                np.savez_compressed(f,**arrays)
            opening.update(file=path.name,frames=record["frames"]+OPENING_STEPS,
                           base_sha256=record["sha256"],sha256=digest(path))

        phase="collection"
        original_capture=sim.Capture
        try:
            for phase in ("collection","independent_replay"):
                trace=sequence.install_trace()
                env=None
                try:
                    sim.mplib.set_global_seed(seed)
                    env=make_env()
                    if phase=="collection":
                        result=sequence.run_lane(env,lane,ref,scene,None,tucked,directory/"lane.json",trace,
                            430,True,.003,True,True,record_episodes=directory/"episodes",audit_starts=True,
                            first_retirement_context=candidate)
                        if not result["completed_without_prior_row_disturbance"]:
                            row=result["rows"][-1] if result["rows"] else {}
                            raise sim.Rejected(row.get("error") or result.get("error") or "Expert suffix did not exit")
                    else:
                        info=evidence["replay"]
                        info["rows"]=replay(env,lane,ref,scene,tucked,result,directory,on_opening_replayed=on_opening,
                                             replay_audit=info,first_retirement_context=candidate)
                finally:
                    sim.Capture=original_capture
                    if env is not None:
                        env.close()
            evidence["examples"]=certify(directory,lane,rules,candidate,result,evidence["replay"],opening)
            evidence.update(accepted=True,opening=opening)
            evidence.update(lane_sha256=digest(directory/"lane.json"),
                            trace_sha256={x["trace"]:digest(directory/x["trace"]) for x in result["rows"]})
        except (sim.Rejected,ContextMismatch) as exc:
            evidence.update(rejected_at=phase,reason=str(exc))
        save_json(directory/"acceptance.json",evidence)
        summary.append(evidence)
        save_json(output/"summary.json",summary)
    # Even zero candidates or accepted lanes is a closed, informative capture result.
    save_json(output/"summary.json",summary)
    manifest=output/"verified_next_rows.json"
    save_json(manifest,dict(protocol=VIEW,protocol_sha256=digest(output/"protocol.json"),
                        summary_sha256=digest(output/"summary.json"),
                        examples=[r for e in summary if e["accepted"] for r in e["examples"]]))
    save_json(output/"finished.json",dict(attempted=len(summary),verified=sum(e["accepted"] for e in summary),
                                         training_view_sha256=digest(manifest),promoted=False))


def _read_single_view(rebuilt, view):
    protocol, report, terminal = (load(view/n) for n in ("protocol.json","summary.json","finished.json"))
    source, fit=Path(protocol["source_comparison"]),Path(protocol["source_fit"])
    ready=review(source,rebuilt,fit=fit)
    expected=[r for r in ready["results"] if r["status"]=="requires_physical_recheck"]
    manifest=view/"verified_next_rows.json"
    m=load(manifest)
    if (protocol["protocol"]!=PROTOCOL or not ready["terminal_source"] or protocol["source_review"]!=ready
            or protocol["candidates"]!=expected or [r["actor"] for r in report]!=[r["actor"] for r in expected]
            or m["protocol"]!=VIEW or m["protocol_sha256"]!=digest(view/"protocol.json")
            or m["summary_sha256"]!=digest(view/"summary.json") or terminal["promoted"]
            or terminal["training_view_sha256"]!=digest(manifest) or terminal["attempted"]!=len(report)
            or terminal["verified"]!=sum(r["accepted"] for r in report)):
        raise ValueError("The post-retirement training view failed its frozen-source or replay seal")
    p=load(source/"protocol.json")
    lanes={lane[0]["actor"]:lane for lane in p["lanes"]}
    rows=[]
    for a,w in zip(report,expected,strict=True):
        lane=lanes[w["actor"]]
        folder=directory_for(view,lane[0])
        if load(folder/"acceptance.json")!=a:
            raise ValueError("Post-retirement per-column replay receipt changed")
        if a["accepted"]:
            pth=folder/"lane.json"
            live=load(pth)
            if (a["lane_sha256"]!=digest(pth)
                    or set(a["trace_sha256"])!={r["trace"] for r in live["rows"]}
                    or any(Path(n).name!=n or digest(folder/n)!=want for n,want in a["trace_sha256"].items())):
                raise ValueError("Post-retirement capture or trace seal changed")
            checked=certify(folder,lane,{k:p[k] for k in LIMIT_KEYS},w,live,a["replay"],a["opening"])
            if checked!=a["examples"]:
                raise ValueError("Post-retirement data no longer matches its capture")
            rows.extend(checked)
    if not rows or rows!=m["examples"] or len({r["job"]["id"] for r in rows})!=len(rows):
        raise ValueError("Missing or duplicated independently verified post-retirement examples")
    return rows,digest(manifest)


def _verified_parts(rebuilt, views):
    paths = [p.resolve(strict=True) for p in views]
    if len(paths)<2 or len(set(paths))!=len(paths):
        raise ValueError("Bundle requires distinct sealed post-retirement captures")
    parts, rows = [], []
    for part in paths:
        records, seal = _read_single_view(rebuilt, part)
        parts.append(dict(path=str(part),sha256=seal))
        rows.extend(records)
    for values in ([r["job"]["id"] for r in rows], [r["job"]["actor"] for r in rows],
                   [Path(r["file"]).resolve(strict=True) for r in rows]):
        if len(set(values)) != len(rows):
            raise ValueError("Bundle would duplicate a post-retirement actor, ID or recording")
    return parts, rows


def _write_bundle(output, parts, rows):
    output.mkdir(exist_ok=False)
    save_json(output/"bundle.json",dict(protocol=BUNDLE,parts=parts,ordered_ids=[r["job"]["id"] for r in rows]))
    return rows, digest(output/"bundle.json")


def seal_bundle(rebuilt, output, views):
    return _write_bundle(output,*_verified_parts(rebuilt,views))


def extend_bundle(rebuilt,output,previous,capture,expected_previous_sha):
    """Append one sealed capture; retain and reverify the original parts, never nest another bundle."""
    path=previous/"bundle.json"
    spec=load(path)
    earlier,seal=read_view(rebuilt,previous)
    if seal!=expected_previous_sha:
        raise ValueError("The prior training bundle no longer matches its fitted weight")
    parts,rows=_verified_parts(rebuilt,[*(Path(p["path"]) for p in spec["parts"]),capture])
    if parts[:-1]!=spec["parts"] or rows[:len(earlier)]!=earlier or len(rows)<=len(earlier):
        raise ValueError("An inherited source changed or no verified suffix was added")
    return _write_bundle(output,parts,rows)


def read_view(rebuilt, view):
    path = view/"bundle.json"
    if not path.is_file():
        return _read_single_view(rebuilt, view)
    if (view/"verified_next_rows.json").exists():
        raise ValueError("An existing capture cannot be interpreted as a bundle")
    spec = load(path)
    if spec["protocol"]!=BUNDLE:
        raise ValueError("Unexpected post-retirement bundle protocol")
    parts, rows = _verified_parts(rebuilt, [Path(p["path"]) for p in spec["parts"]])
    if parts!=spec["parts"] or spec["ordered_ids"]!=[r["job"]["id"] for r in rows]:
        raise ValueError("Post-retirement bundle source changed")
    return rows, digest(path)
