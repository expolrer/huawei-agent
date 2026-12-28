"""Run a diagnostic-only closure retiming pair after an exact first-row retirement."""

import shutil

from audit_depth_grasp_retirement_timing import audit
from depth_grasp_contract import save_json
from depth_grasp_target_anchor import digest, load


PROTOCOL="physical_post_retirement_close_timing_probe_v1"


def require_probe(lane, result, context, alteration, report, forbidden):
    if (not context or not context.get("terminal_source") or context.get("first_pick_trainable",True)
            or report is None or any(x is not None for x in forbidden) or len(lane)!=3
            or len(result["rows"])!=3 or result["reset_after_start"]
            or not result["rows"][0].get("context_only") or result["rows"][0].get("recording")
            or context["second_actor"]!=lane[1]["actor"]):
        raise ValueError("Retirement timing needs intact physical context and must not export labels")
    if alteration is not None and (alteration["row"]!=2 or alteration["actor"]!=context["second_actor"]
            or alteration["first_context_sha256"]!=context["first_trace_sha256"]):
        raise ValueError("Retirement timing cannot change the first pick or an unrelated row")


def plan(rebuilt, view):
    sealed=audit(rebuilt,view)
    targets=[x for x in sealed["results"] if x["status"]=="requires_physical_recheck"]
    return dict(protocol=PROTOCOL,source_view=str(view),source_view_sha256=sealed["training_view_sha256"],
                source_decisions=sealed["results"],candidates=targets,training_records_written=0,
                independently_repeat_intervention=True)


def run(make_env, lanes, ref, scene, tucked, output, rebuilt, view, seed, selected):
    import collect_depth_grasp_pilot as sim
    import evaluate_depth_grasp_sequence as sequence
    from capture_depth_grasp_timing_view import strict_lane_receipt
    from collect_depth_grasp_uninterrupted import replay
    from depth_grasp_next_row_context import ContextMismatch

    if selected!=plan(rebuilt,view):
        raise ValueError("Retirement timing plan changed before physics")
    if shutil.disk_usage(output).free<12*1024**3:
        raise OSError("Dedicated replay disk reserve is below 12 GiB")
    context_by_actor={x["second_actor"]:x for x in load(view/"protocol.json")["candidates"]}
    by_second={lane[1]["actor"]:lane for lane in lanes}
    completed=[]
    for candidate in selected["candidates"]:
        lane=by_second[candidate["actor"]]
        context=context_by_actor[candidate["actor"]]
        source=view/f"level_{candidate['level']}_column_{candidate['column']:02d}"
        result=load(source/"lane.json")
        trial=dict(candidate=candidate,replays={},accepted=False)
        try:
            for stage,alteration in (("reference",None),("retimed",candidate),("independent_retime",candidate)):
                sim.mplib.set_global_seed(seed)
                evidence={}
                trial["replays"][stage]=evidence
                original_capture=sim.Capture
                env=None
                try:
                    # The immutable retirement prefix compares every replayed tick against its saved trace.
                    sequence.install_trace()
                    env=make_env()
                    evidence["rows"]=replay(env,lane,ref,scene,tucked,result,source,early_close=alteration,
                        replay_audit=evidence,first_retirement_context=context,retirement_timing_probe=True)
                finally:
                    sim.Capture=original_capture
                    if env is not None:
                        env.close()
                if not alteration:
                    evidence.update(expected_mutation_frames=0,passed_mutation_frames=0)
                elif evidence["passed_mutation_frames"]!=alteration["planned_mutation_frames"]:
                    raise ValueError("Timing probe changed the expected intervention length")
                if (not strict_lane_receipt(evidence,lane) or not evidence["rows"][0]["context_only"]
                        or evidence["independent_second_entry"]!=context["second_initial_fingerprint"]):
                    raise ValueError("Replay violated fixed-station or uninterrupted stock guards")
            trial["accepted"]=trial["replays"]["retimed"]==trial["replays"]["independent_retime"]
            if not trial["accepted"]:
                trial.update(rejected_at="repeat_comparison",reason="Intervention replay measurements diverged")
        except (sim.Rejected,ContextMismatch) as exc:
            trial.update(rejected_at=stage,reason=str(exc))
        except Exception as exc:
            trial.update(rejected_at=stage,infrastructure_error=str(exc))
            save_json(output/"summary.json",completed+[trial])
            raise
        completed.append(trial)
        save_json(output/"summary.json",completed)
    save_json(output/"finished.json",dict(attempted=len(completed),verified=sum(x["accepted"] for x in completed),
        protocol_sha256=digest(output/"protocol.json"),summary_sha256=digest(output/"summary.json"),
        training_records_written=0,promoted=False))
