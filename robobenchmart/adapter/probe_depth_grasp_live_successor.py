"""Recreate held-out handoffs, inspect the next observation, and execute no new policy commands."""

import shutil
from types import SimpleNamespace

import numpy as np

from audit_depth_grasp_rollout_comparison import audit
from depth_grasp_contract import EXECUTION_CHUNK, save_json
from depth_grasp_next_row_context import ContextMismatch, ContextNeighborContact, replay_first_context, validate_context_commands
from depth_grasp_target_anchor import digest, load
from verify_depth_grasp_lane_evidence import inspect_held_prefix


PROTOCOL = "held_out_live_successor_observation_only_v1"
SOURCE_POLICY = "full_combined_scene_gripper_transition_relative_dit_v1"
TARGETS = {"MineralWater":3,"GrapeSodaCan":2,"ColaZeroCan":2}
SEEDS = (3101,3102)
FEATURES = ("state","slot_in_arm","head_depth_fused_mm","head_valid_raw","head_valid_fused","head_mask",
            "wrist_depth_fused_mm","wrist_valid_raw","wrist_valid_fused")


def protected_history(folder, row):
    trace_name = row["trace"]
    if trace_name!=trace_name.split("/")[-1] or "\\" in trace_name:
        raise ValueError("Exact replay needs a local trace filename")
    path = folder/trace_name
    t = load(path)
    if t["preparation"] or t["between_pick_transition"] or len(t["steps"])!=row["steps"]:
        raise ValueError("A rehearsal cannot replace or omit a preparation action")
    validate_context_commands(t["steps"])
    return dict(path=trace_name,sha256=digest(path),steps=len(t["steps"]))


def plan(rebuilt, comparison):
    fit = comparison.parent/"fit"
    verified = audit(comparison,fit=fit)
    p = load(comparison/"protocol.json")
    data = load(fit/"protocol.json")
    capture_sha = digest(rebuilt/"collection/protocol.json")
    if (p["protocol"]!=SOURCE_POLICY or p["rebuilt_provenance_sha256"]!=capture_sha
            or p.get("learned_policy_uses_simulator_planning_geometry") or p.get("requires_physical_return_to_arrival")
            or p.get("arm_command_intervention") or p.get("simulator_grasp_flag_used_only_for_paired_grip_latch")
            or data["rebuilt_manifest_sha256"]!=digest(rebuilt/"training_manifest.json")
            or p["gripper_transition_sources_sha256"]!=data["gripper_transition_sources_sha256"]
            or any(p[k]!=data[k] for k in ("aligned_training_view_sha256","corrective_training_view_sha256",
                                           "late_corrective_training_view_sha256"))):
        raise ValueError("Probe needs the exact frozen pure policy and original scene")
    seen = set()
    cases = []
    for lane in p["lanes"][:verified["counts"].get("completed",0)]:
        j = lane[0]
        sku = j["sku"]
        if sku not in TARGETS:
            continue
        key = [j["level"],j["column"]]
        if sku in seen or key not in p["held_out_columns"] or key in p["trained_columns"]:
            raise ValueError("Observation probe may not use a training column or ambiguous SKU")
        seen.add(sku)
        target_row = TARGETS[sku]
        folder = comparison/"learned"
        path = folder/f"level_{key[0]}_column_{key[1]:02d}.json"
        archived = load(path)
        row = dict(sku=sku,level=key[0],column=key[1],target_row=target_row,trainable=False,
                   archived_lane_path=path.name,archived_lane_sha256=digest(path))
        cases.append(row)
        picks = archived["rows"]
        checks = inspect_held_prefix(folder,lane,archived,p)
        if (archived["reset_after_start"] or len(picks)<target_row
                or checks["physical_held_exits"]<target_row-1):
            row.update(status="no_verified_live_entry")
            continue
        for i,pick in enumerate(picks[:target_row]):
            start = pick["initial_fingerprint"]
            if (not start or pick["row"]!=i+1 or pick["actor"]!=lane[i]["actor"]
                    or pick["from_live_scene"]!=(i>0) or set(start["stock"])!={x["actor"] for x in lane[i:]}):
                raise ValueError("Probe could not bind the exact remaining instances")
        try:
            preceding = [protected_history(folder,pick) for pick in picks[:target_row-1]]
        except ContextNeighborContact as exc:
            row.update(status="skipped_archived_neighbor_contact",contact_step=exc.step)
            continue
        target = picks[target_row-1]
        target_trace = folder/target["trace"]
        if target_trace.parent!=folder or not target_trace.is_file():
            raise ValueError("Cannot locate archived successor commands")
        row.update(status="requires_exact_observation_replay",contexts=preceding,target_actor=target["actor"],
                   expected_entry=target["initial_fingerprint"],target_trace_sha256=digest(target_trace))
    return dict(protocol=PROTOCOL,terminal_source=verified["terminal"],source_protocol_sha256=digest(comparison/"protocol.json"),
                checkpoint_sha256=verified["checked_weight_sha256"],cases=cases,training_records_written=0)


def observation_report(frame, policy):
    import torch
    from train_depth_grasp_dit import depth_input

    observation = {k:np.asarray([frame[k]]) for k in FEATURES}
    head = depth_input(observation,0,"head").numpy()
    mask = frame["head_mask"].astype(bool)
    raw_roi = mask & frame["head_valid_raw"].astype(bool)
    encoded = head[3].astype(bool)
    valid = encoded & (head[2]>0)
    if not mask.any():
        raise ContextMismatch("Archived successor no longer has a visible target mask")
    if not all(np.isfinite(v).all() for v in observation.values()):
        raise ValueError("Nonfinite synchronized observation")
    decoded = []
    for seed in SEEDS:
        q = policy.predict(observation,torch.Generator("cpu").manual_seed(seed))[:EXECUTION_CHUNK]
        if q.shape!=(EXECUTION_CHUNK,8) or not np.isfinite(q).all():
            raise ValueError("Invalid diagnostic-only decode")
        decoded.append(dict(seed=seed,gripper=q[:,7].tolist(),arm_delta_from_observed=(q[:,:7]-frame["state"][:7]).tolist()))
    return dict(target_mask_pixels=int(mask.sum()),encoded_target_mask_pixels=int(encoded.sum()),
                raw_valid_target_pixels=int(raw_roi.sum()),encoded_valid_target_pixels=int(valid.sum()),
                encoded_target_median_depth_m=float(np.median(head[0][valid])) if valid.any() else None,
                observed_gripper=float(frame["state"][7]),decoded_cpu_prefixes=decoded)


def run(make_env, lanes, ref, scene, tucked, output, rebuilt, comparison, seed, selected):
    import torch
    import collect_depth_grasp_pilot as sim
    import evaluate_depth_grasp_sequence as sequence
    from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy

    if selected!=plan(rebuilt,comparison) or not selected["terminal_source"]:
        raise ValueError("An unsealed or changed comparison cannot issue replay commands")
    torch.set_num_threads(1)
    p = load(comparison/"protocol.json")
    weights = comparison.parent/"fit/latest.pt"
    policy = RebuiltDiTPolicy(weights,"cpu",digest(rebuilt/"training_manifest.json"),p["aligned_training_view_sha256"],
                             p["corrective_training_view_sha256"],expected_late_corrective_view=p["late_corrective_training_view_sha256"],
                             expected_transition_supervision=True)
    expected_lanes = {lane[0]["sku"]:lane for lane in p["lanes"]}
    summary = []
    for case in selected["cases"]:
        item = dict(sku=case["sku"],target_row=case["target_row"],status=case["status"],accepted=False)
        if case["status"]!="requires_exact_observation_replay":
            summary.append(item)
            continue
        if shutil.disk_usage(output).free<12*1024**3:
            raise OSError("Dedicated disk reserve is below 12 GiB")
        lane = expected_lanes[case["sku"]]
        if lane not in lanes:
            raise ValueError("Scene roster no longer contains the exact held-out lane")
        source = comparison/"learned"
        archived_path = source/case["archived_lane_path"]
        if digest(archived_path)!=case["archived_lane_sha256"]:
            raise ValueError("Archived lane changed")
        archived = load(archived_path)["rows"]
        target = archived[case["target_row"]-1]
        if digest(source/target["trace"])!=case["target_trace_sha256"]:
            raise ValueError("Archived successor command evidence changed")
        original = load(source/target["trace"])["steps"]
        sim.mplib.set_global_seed(seed)
        prior_capture = sim.Capture
        trace = sequence.install_trace()
        env = None
        try:
            env = make_env()

            def pick_same_prefix(env, actors, origin):
                obs,actor,shelf,slot,body,_,job = actors
                i = job["row"]-1
                row = archived[i]
                live=sequence.pick_start_fingerprint(env,actors,
                    SimpleNamespace(objects=env.unwrapped.actors["products"]),lane[i:])
                if live!=row["initial_fingerprint"] or job["actor"]!=row["actor"]:
                    raise ContextMismatch("Replay differs from the archived camera, arm, body or stock fingerprint")
                with sim.Capture(env,obs,actor,shelf,slot,retain_frames=False,body_target=body) as cap:
                    cap.origin = origin.copy()
                    cap.register_rear(job)
                    if job["row"]==case["target_row"]:
                        measured=sim.collect.arm_state(cap.unwrapped,cap.joint_names)
                        item["observation"]=observation_report(cap.read(np.r_[measured,body,0.,0.]),policy)
                        item["recorded_successor_gripper_commands"]=[f["command_gripper"] for f in original[:EXECUTION_CHUNK]]
                        return dict(held_clear=False,steps=0,diagnosis_only=True,error="Stopped before issuing successor actions")
                    bound = case["contexts"][i]
                    path = source/bound["path"]
                    if digest(path)!=bound["sha256"]:
                        raise ValueError("The archived prefix changed during the probe")
                    steps = load(path)["steps"]
                    replay_first_context(cap,dict(status="requires_physical_recheck",terminal_source=True,
                        first_pick_trainable=False,initial_fingerprint=live,expected_frames=steps),live)
                    return dict(held_clear=True,steps=len(steps),context_only=True)

            trajectory = sequence.run_lane(env,lane,ref,scene,None,tucked,output/f"{case['sku']}.json",trace,None,
                False,0.,True,True,trace_stock_contacts=True,live_pick=pick_same_prefix,audit_starts=True)
            last = trajectory["rows"][-1] if trajectory["rows"] else {}
            item["accepted"] = (not trajectory["reset_after_start"] and len(trajectory["rows"])==case["target_row"]
                and last.get("diagnosis_only") is True and last.get("steps")==0
                and last.get("initial_fingerprint")==case["expected_entry"] and "observation" in item)
            if not item["accepted"]:
                item["reason"]=last.get("error") or trajectory.get("error") or "Incomplete exact replay"
        except ContextMismatch as exc:
            item["reason"]=str(exc)
        finally:
            sim.Capture = prior_capture
            if env is not None:
                env.close()
        item["successor_steps_executed"]=0
        summary.append(item)
    save_json(output/"summary.json",summary)
    save_json(output/"finished.json",dict(cases=len(summary),verified=sum(x["accepted"] for x in summary),
        successor_steps_executed=0,training_records_written=0,promoted=False,
        summary_sha256=digest(output/"summary.json")))
