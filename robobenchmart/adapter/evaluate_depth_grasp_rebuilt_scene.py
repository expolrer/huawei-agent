"""Run the full zero-gap shelf against geometric and learned policies in one frozen scene."""

import argparse
from collections import Counter
from pathlib import Path
import signal

import collect_depth_grasp_pilot as sim
import evaluate_depth_grasp_sequence as sequence
from depth_grasp_contract import save_json
from depth_grasp_action_encoding import OBSERVED_RELATIVE
from depth_grasp_support_geometry import same_mass_properties
from diagnose_depth_grasp_bottle_foot import collision_overrides, physical_attributes, snapshot
from diagnose_depth_grasp_matched import GuardedTrajectory
from evaluate_depth_grasp_dit import build_manifest, rollout_prepared
from rebuild_depth_grasp_fixed_scene import load
from train_depth_grasp_phase_bc import digest, read_cohort
from verify_depth_grasp_lane_evidence import corrected_scene_training_gate, matched_prefix_mae, verify_pass


MAX_PREFIX=60


def roster(manifest):
    by_slot={}
    for job in manifest["jobs"]:
        if not any(job["errors"]):
            by_slot.setdefault((job["level"],job["column"]),[]).append(job)
    lanes=[by_slot[k] for k in sorted(by_slot)]
    if len(lanes)!=36 or any([j["row"] for j in lane]!=[1,2,3] for lane in lanes):
        raise ValueError("The verification roster is not the complete 108-instance shelf")
    return lanes


def prefix_comparison(expert, player, expert_folder, player_folder):
    output=[]
    for a,b in zip(expert["rows"],player["rows"]):
        if a["row"]!=b["row"] or a["actor"]!=b["actor"]:
            raise ValueError("Different physical target in paired trial")
        matched=(a["initial_fingerprint"] is not None and a["initial_fingerprint"]==b["initial_fingerprint"])
        detail=dict(row=a["row"],actor=a["actor"],matched_initial_pose_and_observation=matched,mae=None)
        if matched:
            x=load(expert_folder/a["trace"])
            y=load(player_folder/b["trace"])
            detail["mae"]=matched_prefix_mae(x["preparation"]+x["steps"],y["preparation"]+y["steps"],MAX_PREFIX)
        output.append(detail)
    return output


def main(run, rebuilt, output, visual_anchor=None, return_home=False, held_out_only=False, prefix_dit=None,
         aligned=None, direct_return_first=False, paired_return_baseline=None, paired_grip_latch_baseline=None,
         corrective=None,endpoint_ik_baseline=None,arm_dynamics_baseline=None,target_relative_observation=False,
         joint_velocity=False,late_corrective=None,next_row_corrective=None,record_decoded_plans=False,
         rear_idle_comparison=None,rear_idle_fit=None,gripper_transition_supervision=False,timing_view=None,
         pose_corrective=None,opening_arm_supervision=False,confirmed_hold_supervision=False,
         approach_launch_supervision=False):
    if (rear_idle_comparison is None)!=(rear_idle_fit is None):
        raise ValueError("Rear idle control requires the original sealed comparison and its fit")
    rear_idle=rear_idle_comparison is not None
    if rear_idle and any((visual_anchor,return_home,held_out_only,prefix_dit,aligned,direct_return_first,
                          paired_return_baseline,paired_grip_latch_baseline,corrective,endpoint_ik_baseline,
                          arm_dynamics_baseline,target_relative_observation,joint_velocity,late_corrective,
                          next_row_corrective,record_decoded_plans,gripper_transition_supervision,timing_view,pose_corrective,
                          opening_arm_supervision,confirmed_hold_supervision,approach_launch_supervision)):
        raise ValueError("Stationary stock control cannot execute any policy or intervention")
    if gripper_transition_supervision and (prefix_dit is None or late_corrective is None
            or next_row_corrective is not None or paired_return_baseline is not None or return_home
            or held_out_only or visual_anchor is not None):
        raise ValueError("Transition supervision must use the complete unchanged late-corrective evaluation")
    if timing_view is not None and (prefix_dit is None or aligned is None or any((corrective,late_corrective,
            next_row_corrective,target_relative_observation,joint_velocity,gripper_transition_supervision,
            visual_anchor,return_home,held_out_only,endpoint_ik_baseline,paired_return_baseline,
            paired_grip_latch_baseline,arm_dynamics_baseline))):
        raise ValueError("Timing replacement requires the original full pure-policy benchmark")
    if pose_corrective is not None and (prefix_dit is None or aligned is None or late_corrective is None
            or any((timing_view,gripper_transition_supervision,paired_grip_latch_baseline,
                    paired_return_baseline,endpoint_ik_baseline,arm_dynamics_baseline,visual_anchor,return_home,held_out_only))):
        raise ValueError("Pose recovery must use the original full pure-policy benchmark")
    if direct_return_first and not return_home:
        raise ValueError("The direct path is only used for a separately scored physical return trial")
    if opening_arm_supervision and (not all((prefix_dit,aligned,corrective,late_corrective))
            or any((next_row_corrective,timing_view,pose_corrective,gripper_transition_supervision,
                    paired_grip_latch_baseline,paired_return_baseline,endpoint_ik_baseline,arm_dynamics_baseline,
                    visual_anchor,return_home,held_out_only,target_relative_observation,joint_velocity))):
        raise ValueError("Opening-arm supervision requires the complete unassisted late-corrective evaluation")
    if confirmed_hold_supervision and (not all((prefix_dit,aligned,corrective,late_corrective,next_row_corrective))
            or any((opening_arm_supervision,timing_view,pose_corrective,gripper_transition_supervision,
                    paired_grip_latch_baseline,paired_return_baseline,endpoint_ik_baseline,arm_dynamics_baseline,
                    visual_anchor,return_home,held_out_only,target_relative_observation,joint_velocity))):
        raise ValueError("Confirmed hold requires the unchanged pure 36-column post-retirement comparison")
    if approach_launch_supervision and (not all((prefix_dit,aligned,corrective,late_corrective)) or
            any((opening_arm_supervision,confirmed_hold_supervision,next_row_corrective,timing_view,pose_corrective,
                 gripper_transition_supervision,paired_grip_latch_baseline,paired_return_baseline,endpoint_ik_baseline,
                 arm_dynamics_baseline,visual_anchor,return_home,held_out_only,target_relative_observation,joint_velocity))):
        raise ValueError("Approach launch requires the complete unassisted late-corrective benchmark")
    paired_return=paired_return_baseline is not None
    paired_latch=paired_grip_latch_baseline is not None
    paired_dynamics=arm_dynamics_baseline is not None
    if record_decoded_plans and (prefix_dit is None or visual_anchor is not None or return_home
            or paired_return or paired_latch or paired_dynamics or endpoint_ik_baseline is not None):
        raise ValueError("Decoded horizon logging is only for an unchanged pure DiT rollout")
    if next_row_corrective is not None and late_corrective is None:
        raise ValueError("Post-retirement evaluation requires all frozen correction views")
    if late_corrective is not None and (corrective is None or joint_velocity or target_relative_observation
            or endpoint_ik_baseline is not None or paired_dynamics or paired_latch):
        raise ValueError("Late recovery evaluation only permits the two sealed correction views")
    if joint_velocity and (corrective is None or target_relative_observation
                           or endpoint_ik_baseline is not None or paired_dynamics or paired_latch):
        raise ValueError("Joint velocity comparison requires an otherwise unchanged corrective evaluation")
    if target_relative_observation and (prefix_dit is None or aligned is None or return_home or held_out_only
            or any(x is not None for x in (visual_anchor,corrective,endpoint_ik_baseline,arm_dynamics_baseline,
                                          paired_return_baseline,paired_grip_latch_baseline))):
        raise ValueError("Target observation comparison requires the full pure-policy benchmark")
    if paired_dynamics and (prefix_dit is None or any(x is not None for x in (visual_anchor,
            paired_return_baseline,paired_grip_latch_baseline,endpoint_ik_baseline)) or return_home or held_out_only):
        raise ValueError("Arm dynamics comparison must isolate command smoothing on the full original roster")
    if endpoint_ik_baseline is not None and (any(x is not None for x in (visual_anchor,prefix_dit,aligned,corrective,
            paired_return_baseline,paired_grip_latch_baseline)) or return_home or held_out_only):
        raise ValueError("Endpoint diagnosis is separate from policy and intervention evaluations")
    if corrective is not None and (prefix_dit is None or aligned is None or held_out_only or return_home
                                   or paired_return or visual_anchor is not None):
        raise ValueError("Corrective DiT validation must preserve the same full 36-column pure-policy test")
    if paired_return and (prefix_dit is None or not return_home or not direct_return_first or held_out_only):
        raise ValueError("A paired return test requires a learned checkpoint, guarded direct return and full roster")
    if paired_latch and (prefix_dit is None or paired_return or return_home or held_out_only):
        raise ValueError("Grip-latch trials must isolate the grip intervention from any physical return")
    data=run/"verified_pilot50/verified_episodes"
    train,val=read_cohort(data)
    held_out={(r["job"]["level"],r["job"]["column"]) for r in val}
    capture=rebuilt/"collection/protocol.json"
    finish=load(rebuilt/"finished.json")
    saved=load(rebuilt/"training_manifest.json")
    proof=load(capture)
    scene_path=Path(sim.SCENE_ROOT)
    scene=load(scene_path/"manifest.json")
    if (not finish["not_promoted"] or proof["protocol"]!="combined_fixed_station_capture_v1" or
            proof["source_scene_sha256"]!=digest(scene_path/"manifest.json") or
            proof["split_sha256"]!=digest(data/"progress.json") or
            saved["capture_protocol_sha256"]!=digest(capture) or
            sorted(map(tuple,proof["excluded_validation_columns"]))!=sorted(held_out)):
        raise ValueError("Rebuilt scene, split, or lineage changed")
    records=saved["examples"]
    eligible,num_lanes,levels=corrected_scene_training_gate(records,held_out)
    if (eligible,num_lanes)!=(finish["fitted"],finish["accepted_lanes"]) or levels!=saved["layer_coverage"]:
        raise ValueError("Training eligibility differs from the rebuilt receipt")
    trained_columns={(r["job"]["level"],r["job"]["column"]) for r in records}
    for r in records:
        p=Path(r["file"]).resolve(strict=True)
        if not p.is_relative_to((rebuilt/"collection").resolve()) or digest(p)!=r["sha256"]:
            raise ValueError("Rebuilt training recording changed or escaped its lineage")
    policy=None
    model_sha=None
    view_sha=None
    corrective_sha=None
    late_sha=None
    next_sha=None
    timing_sha=None
    pose_sha=None
    if aligned is not None:
        if prefix_dit is None:
            raise ValueError("An aligned training view is specific to its DiT checkpoint")
        from align_depth_grasp_opening import read_aligned
        aligned_records,view_sha=read_aligned(rebuilt,records,aligned)
        if timing_view is not None:
            from capture_depth_grasp_timing_view import read_view
            _,timing_sha=read_view(rebuilt,aligned_records,val,timing_view)
    if corrective is not None:
        from depth_grasp_corrective_view import read_recovery_views
        recovery_rows,corrective_sha,late_sha=read_recovery_views(rebuilt,records,val,corrective,late_corrective)
    if pose_corrective is not None or next_row_corrective is not None:
        from depth_grasp_corrective_view import read_supplemental_views
        successor_rows,next_sha,pose_rows,pose_sha=read_supplemental_views(
            rebuilt,aligned_records,val,recovery_rows,next_root=next_row_corrective,pose_root=pose_corrective)
    if prefix_dit is not None:
        from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy
        checkpoint=prefix_dit/"latest.pt"
        model_sha=digest(checkpoint)
        trained=load(prefix_dit/"finished.json")
        opening_sha=None
        confirmed_sha=None
        launch_sha=None
        combined_cohort=None
        if (not eligible or visual_anchor is not None or (return_home and not paired_return)
                or model_sha!=trained["candidate_sha256"]):
            raise ValueError("Pure rebuilt-DiT evaluation needs its training receipt and unchanged action protocol")
        if next_sha is not None and pose_sha is not None:
            combined_cohort=(aligned_records+recovery_rows+successor_rows+pose_rows,val)
        if gripper_transition_supervision:
            from depth_grasp_transition_supervision import COEFFICIENT, TRANSITION_SUPERVISION
            fit_protocol=load(prefix_dit/"protocol.json")
            if (fit_protocol["gripper_transition_supervision"]!=TRANSITION_SUPERVISION
                    or fit_protocol["gripper_transition_loss_coefficient"]!=COEFFICIENT
                    or fit_protocol["gripper_transition_sources_sha256"]!=digest(
                        prefix_dit/"gripper_transition_sources.json")):
                raise ValueError("Transition weights do not match their verified label receipt")
        elif opening_arm_supervision:
            from depth_grasp_opening_supervision import COEFFICIENT, OPENING_ARM_SUPERVISION, verify_receipt
            fit_protocol=load(prefix_dit/"protocol.json")
            receipt=prefix_dit/"opening_arm_sources.json"
            opening_sha=digest(receipt)
            verify_receipt(load(receipt),aligned_records)
            if (fit_protocol.get("opening_arm_supervision")!=OPENING_ARM_SUPERVISION
                    or fit_protocol.get("opening_arm_loss_coefficient")!=COEFFICIENT
                    or fit_protocol.get("opening_arm_sources_sha256")!=opening_sha):
                raise ValueError("Opening weights do not match the original starting label receipt")
        elif confirmed_hold_supervision:
            from depth_grasp_confirmed_hold_supervision import CONFIRMED_HOLD_SUPERVISION, cohort_sources
            from depth_grasp_opening_supervision import COEFFICIENT
            receipt=prefix_dit/"confirmed_hold_sources.json"
            confirmed_sha=digest(receipt)
            reference=cohort_sources(rebuilt,aligned_records,recovery_rows,successor_rows,
                                     corrective,late_corrective,next_row_corrective)
            fit_protocol=load(prefix_dit/"protocol.json")
            if (reference!=load(receipt) or fit_protocol.get("confirmed_hold_supervision")!=CONFIRMED_HOLD_SUPERVISION
                    or fit_protocol.get("confirmed_hold_loss_coefficient")!=COEFFICIENT
                    or fit_protocol.get("confirmed_hold_sources_sha256")!=confirmed_sha):
                raise ValueError("Confirmed hold weights do not match the original protected hold evidence")
        elif approach_launch_supervision:
            from depth_grasp_approach_launch import APPROACH_LAUNCH_SUPERVISION, COEFFICIENT, sources
            receipt=prefix_dit/"approach_launch_sources.json"
            launch_sha=digest(receipt)
            reference,_=sources(aligned_records+recovery_rows)
            fit_protocol=load(prefix_dit/"protocol.json")
            if (reference!=load(receipt) or fit_protocol.get("approach_launch_supervision")!=APPROACH_LAUNCH_SUPERVISION
                    or fit_protocol.get("approach_launch_loss_coefficient")!=COEFFICIENT
                    or fit_protocol.get("approach_launch_sources_sha256")!=launch_sha):
                raise ValueError("Approach launch mode does not match its hashed supervision sources")
        policy=RebuiltDiTPolicy(checkpoint,"cuda",digest(rebuilt/"training_manifest.json"),view_sha,corrective_sha,
                                expected_target_observation=target_relative_observation,
                                expected_joint_velocity=joint_velocity,expected_late_corrective_view=late_sha,
                                expected_next_row_view=next_sha,
                                expected_transition_supervision=gripper_transition_supervision,
                                expected_timing_view=timing_sha,expected_pose_view=pose_sha,
                                expected_opening_arm_sources=opening_sha,expected_confirmed_hold_sources=confirmed_sha,
                                expected_approach_launch_sources=launch_sha,expected_cohort=combined_cohort)
    elif eligible and endpoint_ik_baseline is None and not rear_idle:
        path=rebuilt/"model/model.npz"
        validation=load(rebuilt/"model/validation.json")
        want=dict(model_sha256=digest(path),corrected_scene_collection_sha256=digest(capture),
                  replay_summary_sha256=digest(rebuilt/"collection/summary.json"),
                  train_episode_ids=[r["job"]["id"] for r in records],
                  validation_episode_ids=[r["job"]["id"] for r in val])
        if any(validation.get(k)!=v for k,v in want.items()):
            raise ValueError("Rebuilt policy does not match accepted independent replays")
        policy=GuardedTrajectory(path)
        model_sha=want["model_sha256"]
    anchored=None
    anchor_sha=None
    if visual_anchor is not None:
        from depth_grasp_anchored_pick import AnchoredPick
        anchor_receipt=load(visual_anchor/"finished.json")
        anchor_checkpoint=visual_anchor/"visual_anchor.npz"
        anchor_sha=digest(anchor_checkpoint)
        if (policy is None or anchor_sha!=anchor_receipt["weights_sha256"] or
                anchor_receipt["rebuilt_manifest_sha256"]!=digest(rebuilt/"training_manifest.json")):
            raise ValueError("Anchored evaluation needs a matched fitted endpoint and orientation policy")
        anchored=AnchoredPick(policy,anchor_checkpoint)
    manifest=build_manifest(scene)
    lanes=roster(manifest)
    idle_cases={}
    if rear_idle:
        from depth_grasp_rear_idle_control import PROTOCOL, cases, verdict
        idle_plan=cases(rear_idle_comparison,rebuilt,rear_idle_fit,lanes)
        idle_cases=idle_plan.pop("attempted_cases")
        if not idle_cases:
            raise ValueError("No verified rear-guard case without measured robot contact")
    by_sku={lane[0]["sku"]:lane for lane in lanes}
    if held_out_only:
        lanes=[lane for lane in lanes if (lane[0]["level"],lane[0]["column"]) in held_out]
        if len(lanes)!=9:
            raise ValueError("All nine originally held-out columns are required")
    controls=dict(manifest["control"],control_hz=20)
    tuck_id,tucked=sequence.training_tuck(data,[r for r in train if r["job"]["id"] not in {7,11,15,31,33}])
    if tuck_id!=proof["tuck_id"] or proof["seed"]!=20261115:
        raise ValueError("Rebuilt scene preparation differs from the acceptance protocol")
    assets={}
    paths={}
    for sku,asset in proof["assets"].items():
        if not sku.isalnum() or sku not in by_sku:
            raise ValueError("Unknown corrected asset identity")
        src=(scene_path/"scene/bottles"/(sku+".glb")).resolve(strict=True)
        dst=Path(asset["path"]).resolve(strict=True)
        if digest(src)!=asset["visual_sha256"] or digest(dst)!=asset["sha256"]:
            raise ValueError("Corrected asset bytes changed")
        assets[src]=dst
        paths[sku]=src
    limits=dict(maximum_future_translation_m=sequence.MAX_FUTURE_SHIFT_M,
        maximum_future_rotation_deg=sequence.MAX_FUTURE_ROTATION_DEG,
        maximum_base_rotation_deg=sequence.MAX_BASE_ROTATION_DEG)
    endpoint_references={}
    if endpoint_ik_baseline is not None:
        from depth_grasp_endpoint_ik_probe import endpoint_cases, endpoint_report, exact_probe_prefix
        endpoint_references=endpoint_cases(endpoint_ik_baseline,lanes,digest(capture),limits)
        if not endpoint_references:
            raise ValueError("No third-row endpoint failure with an intact prefix")
        lanes=[lane for lane in lanes if (lane[0]["level"],lane[0]["column"]) in endpoint_references]
    if return_home:
        limits["requires_physical_return_to_arrival"]=True
    pairing={}
    if record_decoded_plans:
        pairing["decoded_plan_logging"]="preclip_actions_and_unexecuted_tail_v1"
    if paired_return or paired_latch or paired_dynamics:
        from depth_grasp_return_pairing import read_reference, read_first_retirement, first_retirement_match
        baseline=(paired_return_baseline if paired_return else paired_grip_latch_baseline
                  if paired_latch else arm_dynamics_baseline)
        prior, receipt=read_reference(baseline,lanes,model_sha,digest(capture),view_sha,limits,
                                      corrective_sha=corrective_sha if paired_dynamics or paired_latch else None)
        pairing=dict(no_return_reference_sha256=receipt,can_only_intervene_after_verified_retirement=paired_return,
                     requires_identical_first_pick_trace=paired_return)
        if paired_latch:
            from depth_grasp_latch_pairing import loss_candidate, same_unmodified_prefix
            pairing.update(simulator_grasp_flag_used_only_for_paired_grip_latch=True,
                           requires_identical_trace_through_unmodified_six_step_hold=True)
    output.mkdir()
    name=PROTOCOL if rear_idle else "fixed_scene_arrival_return_v1" if return_home else "full_combined_scene_policy_geometry_pair_v1"
    if rear_idle:
        pairing.update(idle_plan,stationary_cases=list(idle_cases.values()),
                       stationary_control_only=True,training_records_written=0)
    if direct_return_first:
        name="fixed_scene_arrival_return_direct_first_v2"
    if prefix_dit is not None:
        name="full_combined_scene_rebuilt_prefix_dit_v1" if aligned is None else "full_combined_scene_opening_aligned_dit_v1"
        if policy.action_encoding == OBSERVED_RELATIVE:
            name = "full_combined_scene_observed_relative_dit_v1"
    if corrective is not None:
        name="full_combined_scene_corrective_relative_dit_v1"
    if late_corrective is not None:
        name="full_combined_scene_late_corrective_relative_dit_v1"
        pairing["late_corrective_training_view_sha256"]=late_sha
    if gripper_transition_supervision:
        name="full_combined_scene_gripper_transition_relative_dit_v1"
        pairing.update(gripper_transition_supervision=TRANSITION_SUPERVISION,
                       gripper_transition_sources_sha256=fit_protocol["gripper_transition_sources_sha256"])
    if opening_arm_supervision:
        name="full_combined_scene_opening_arm_relative_dit_v1"
        pairing.update(opening_arm_supervision=OPENING_ARM_SUPERVISION,
                       opening_arm_sources_sha256=opening_sha)
    if timing_sha is not None:
        name="full_combined_scene_timing_replacement_relative_dit_v1"
        pairing["timing_replacement_view_sha256"]=timing_sha
    if pose_sha is not None:
        name="full_combined_scene_pose_corrective_relative_dit_v1"
        pairing["pose_corrective_view_sha256"]=pose_sha
    if next_sha is not None:
        name=("full_combined_scene_post_retirement_pose_corrective_relative_dit_v1" if pose_sha is not None
              else "full_combined_scene_post_retirement_relative_dit_v1")
        pairing["next_row_training_view_sha256"]=next_sha
    if confirmed_hold_supervision:
        name="full_combined_scene_confirmed_hold_relative_dit_v1"
        pairing.update(confirmed_hold_supervision=CONFIRMED_HOLD_SUPERVISION,confirmed_hold_sources_sha256=confirmed_sha)
    if approach_launch_supervision:
        name="full_combined_scene_approach_launch_relative_dit_v1"
        pairing.update(approach_launch_supervision=APPROACH_LAUNCH_SUPERVISION,approach_launch_sources_sha256=launch_sha)
    if joint_velocity:
        from depth_grasp_joint_velocity import JOINT_VELOCITY
        name="full_combined_scene_corrective_velocity_dit_v1"
        pairing["joint_velocity_protocol"]=JOINT_VELOCITY
    if target_relative_observation:
        from depth_grasp_target_observation import TARGET_OBSERVATION
        if policy.action_encoding!=OBSERVED_RELATIVE:
            raise ValueError("Target observation policy must preserve the relative-action control")
        name="full_combined_scene_target_relative_observation_dit_v1"
        pairing["target_observation_protocol"]=TARGET_OBSERVATION
    if paired_dynamics:
        from depth_grasp_command_dynamics import ARM_DYNAMICS
        name="paired_corrective_arm_dynamics_only_v1" if corrective_sha else "paired_arm_dynamics_only_v2"
        controls=dict(controls,diagnostic_arm_command_dynamics=ARM_DYNAMICS)
        pairing["arm_command_intervention"]=ARM_DYNAMICS
    if endpoint_ik_baseline is not None:
        name="paired_geometry_third_row_endpoint_ik_probe_v1"
        pairing["source_geometry_endpoint_references"] = {f"{k[0]}:{k[1]}":
              {f:v[f] for f in ("source_sha256","trace_sha256")} for k,v in endpoint_references.items()}
    if paired_return:
        name="paired_learned_policy_physical_return_v1"
    if paired_latch:
        name="paired_corrective_simulator_grip_latch_v1" if corrective_sha else "paired_simulator_grip_latch_v1"
    save_json(output/"protocol.json",dict(protocol=name,lanes=lanes,
        held_out_columns=sorted(held_out),trained_columns=sorted(trained_columns),
        all_fixed_stock_columns=not held_out_only and endpoint_ik_baseline is None,
        rebuilt_provenance_sha256=digest(capture),checkpoint_sha256=model_sha,uses_simulator_target_masks=True,
        aligned_training_view_sha256=view_sha,
        corrective_training_view_sha256=corrective_sha,
        dit_action_encoding=policy.action_encoding if prefix_dit is not None else None,
        visual_anchor_sha256=anchor_sha,learned_policy_uses_simulator_planning_geometry=anchored is not None,
        placement_tested=False,paired_prefix_length=MAX_PREFIX,never_promotes=True,**limits,**pairing))
    expert_folder=output/"geometry"
    if not (paired_return or paired_latch or paired_dynamics or rear_idle):
        expert_folder.mkdir()
    player_folder=output/("returned" if paired_return else "latched" if paired_latch else
                          "bounded_arm" if paired_dynamics else "learned")
    if policy is not None:
        player_folder.mkdir()

    def pick(env, actors, origin):
        policy.reset()
        if record_decoded_plans:
            return rollout_prepared(sim,env,policy,actors,controls,guard_origin=origin,record_plans=True)
        return rollout_prepared(sim,env,policy,actors,controls,guard_origin=origin)

    def save_trial(folder,lane,one):
        start=lane[0]
        name=f"level_{start['level']}_column_{start['column']:02d}.json"
        if one["completed_without_prior_row_disturbance"]:
            try:
                one["independent_verification"]=verify_pass(folder,lane,one,limits)
            except ValueError as exc:
                one["independent_rejection"]=str(exc)
        save_json(folder/name,one)
        return "independent_verification" in one

    sim.initialize_sim()
    signal.signal(signal.SIGALRM,sim.planning_timeout)
    ref=sim.reconstruct_reference()
    trace=sequence.install_trace()
    results=[]
    with sim.extended_lift():
        raw=sim.get_env(scene_path/"scene")
        try:
            sim.mplib.set_global_seed(20261115)
            snapshot(raw,lanes[0],ref,scene,tucked)
            objects=raw.unwrapped.actors["products"]
            properties={}
            for sku,src in paths.items():
                lane=by_sku[sku]
                mass=physical_attributes(objects[lane[0]["actor"]])
                if any(not same_mass_properties(mass,physical_attributes(objects[j["actor"]])) for j in lane[1:]):
                    raise ValueError("Original scene product mass changed between rows")
                properties[src]=mass
        finally:
            raw.close()
        with collision_overrides(assets,properties):
            env=sim.get_env(scene_path/"scene")
            try:
                for lane in lanes:
                    first=lane[0]
                    key=first["level"],first["column"]
                    name=f"level_{key[0]}_column_{key[1]:02d}.json"
                    split="held_out" if key in held_out else ("fit" if key in trained_columns else "other_unseen")
                    if rear_idle:
                        if key not in idle_cases:
                            continue
                        case=idle_cases[key]
                        sim.mplib.set_global_seed(proof["seed"])
                        try:
                            report=sequence.matched_settled_idle(env,lane,ref,scene,tucked,
                                expected_start=case["expected_start"],ticks=case["ticks"])
                        except sim.Rejected as exc:
                            report=dict(matched_start=False,executed_ticks=0,preparation_error=str(exc))
                        label=verdict(report,case)
                        save_json(output/name,dict(case=case,report=report,verdict=label))
                        results.append(dict(sku=first["sku"],level=key[0],column=key[1],split=split,
                                            verdict=label,executed_ticks=report["executed_ticks"]))
                        save_json(output/"summary.json",results)
                        continue
                    if paired_dynamics:
                        from depth_grasp_command_dynamics import paired_motion
                        source=arm_dynamics_baseline/"learned"
                        original=load(source/name)
                        if prior[len(results)]["learned_full_pass"]:
                            verify_pass(source,lane,original,limits)
                        sim.mplib.set_global_seed(20261115)
                        changed=sequence.run_lane(env,lane,ref,scene,None,tucked,player_folder/name,trace,None,
                            False,0.,True,True,trace_stock_contacts=True,live_pick=pick,audit_starts=True)
                        passed=save_trial(player_folder,lane,changed)
                        paired=paired_motion(original,changed,source,player_folder,controls["control_hz"])
                        results.append(dict(level=key[0],column=key[1],sku=first["sku"],split=split,
                            original_full_pass=prior[len(results)]["learned_full_pass"],
                            bounded_full_pass=passed,**paired))
                        save_json(output/"summary.json",results)
                        continue
                    if endpoint_ik_baseline is not None:
                        source=endpoint_references[key]

                        def probe(cap,planner,points,result,third_start,opening,folder):
                            if not exact_probe_prefix(source,result,third_start,opening,folder):
                                return dict(paired_prefix_verified=False,goals=[],executed_after_opening=0)
                            return dict(endpoint_report(cap,planner,points),paired_prefix_verified=True)

                        sim.mplib.set_global_seed(20261115)
                        result=sequence.run_lane(env,lane,ref,scene,None,tucked,expert_folder/name,trace,430,
                            True,.003,True,True,trace_stock_contacts=True,audit_starts=True,third_row_endpoint_probe=probe)
                        last=result["rows"][-1] if result["rows"] else {}
                        report=(last.get("plan_audit") or {}).get("endpoint_probe")
                        results.append(dict(sku=first["sku"],level=key[0],column=key[1],probe=report,
                            stopped_reason=last.get("error") or result.get("error")))
                        save_json(output/"summary.json",results)
                        continue
                    if paired_latch:
                        reference_folder=paired_grip_latch_baseline/"learned"
                        original=load(reference_folder/name)
                        loss=loss_candidate(reference_folder,original)
                        item=dict(level=key[0],column=key[1],sku=first["sku"],split=split,
                                  candidate=loss,valid_pair=False,avoided_recorded_loss=None,latched_full_pass=None)
                        if loss is not None:
                            if loss["actor"]!=lane[loss["row"]-1]["actor"]:
                                raise ValueError("Grip intervention must target the exact recorded instance")

                            def latched_pick(env,actors,origin):
                                policy.reset()
                                spec=dict(controls,diagnostic_hold_after_grasp=True) if actors[-1]["actor"]==loss["actor"] else controls
                                return rollout_prepared(sim,env,policy,actors,spec,guard_origin=origin)

                            sim.mplib.set_global_seed(20261115)
                            player=sequence.run_lane(env,lane,ref,scene,None,tucked,player_folder/name,trace,None,
                                False,0.,True,True,trace_stock_contacts=True,live_pick=latched_pick,audit_starts=True)
                            passed=save_trial(player_folder,lane,player)
                            same=same_unmodified_prefix(reference_folder,original,player_folder,player,loss)
                            if same:
                                target=player["rows"][loss["row"]-1]
                                changed=load(player_folder/target["trace"])["steps"]
                                actual_override=bool(target.get("gripper_hold_overrides"))
                                if corrective_sha:
                                    from depth_grasp_latch_pairing import validate_grip_override
                                    actual_override=actual_override and validate_grip_override(reference_folder,original,changed,loss)
                                s=loss["later_loss_step"]
                                survived=len(changed)>=s and bool(changed[s-1].get("event") and changed[s-1]["event"]["held"])
                                # A guarded exit earlier than the recorded loss also disproves that specific loss.
                                avoided=survived or target["held_clear"]
                                same=actual_override
                                item.update(valid_pair=same,avoided_recorded_loss=avoided if same else None,
                                            latched_full_pass=passed if same else None,
                                            target_exit=target["held_clear"],gripper_overrides=target.get("gripper_hold_overrides",0))
                        results.append(item)
                        save_json(output/"summary.json",results)
                        continue
                    if paired_return:
                        reference_folder=paired_return_baseline/"learned"
                        original=load(reference_folder/name)
                        source=read_first_retirement(reference_folder,original,lane,limits)
                        original_pass=prior[len(results)]["learned_full_pass"]
                        if original_pass:
                            verify_pass(reference_folder,lane,original,{k:v for k,v in limits.items()
                                                                      if k!="requires_physical_return_to_arrival"})
                        item=dict(level=key[0],column=key[1],sku=first["sku"],split=split,
                                  baseline_full_pass=original_pass,baseline_first_retired=source is not None,
                                  first_pick_exact=False,valid_pair=False,returned_full_pass=None)
                        if source is not None:
                            sim.mplib.set_global_seed(20261115)
                            player=sequence.run_lane(env,lane,ref,scene,None,tucked,player_folder/name,trace,None,
                                False,0.,True,True,trace_stock_contacts=True,live_pick=pick,audit_starts=True,
                                return_home_before_later_rows=True,direct_return_first=True)
                            passed=save_trial(player_folder,lane,player)
                            repeat=read_first_retirement(player_folder,player,lane,limits)
                            same=first_retirement_match(source,repeat)
                            item.update(first_pick_exact=same,valid_pair=same,returned_full_pass=passed if same else None,
                                transition_steps=[(r.get("arrival_return") or {}).get("ticks",0) for r in player["rows"][1:]],
                                last_error=player["rows"][-1].get("error") if player["rows"] else player.get("error"))
                        results.append(item)
                        save_json(output/"summary.json",results)
                        continue
                    sim.mplib.set_global_seed(20261115)
                    expert=sequence.run_lane(env,lane,ref,scene,None,tucked,expert_folder/name,trace,430,
                        True,.003,True,True,trace_stock_contacts=True,audit_starts=True,
                        return_home_before_later_rows=return_home,direct_return_first=direct_return_first)
                    item=dict(level=key[0],column=key[1],sku=first["sku"],split=split,
                              geometry_full_pass=save_trial(expert_folder,lane,expert),learned_full_pass=None)
                    if policy is not None:
                        sim.mplib.set_global_seed(20261115)
                        player=sequence.run_lane(env,lane,ref,scene,None,tucked,player_folder/name,trace,None,
                            False,0.,True,True,trace_stock_contacts=True,
                            live_pick=anchored if anchored is not None else pick,audit_starts=True,
                            return_home_before_later_rows=return_home,direct_return_first=direct_return_first)
                        item.update(learned_full_pass=save_trial(player_folder,lane,player),
                                    prefix=prefix_comparison(expert,player,expert_folder,player_folder))
                    results.append(item)
                    save_json(output/"summary.json",results)
            finally:
                env.close()
    if paired_dynamics:
        pairs=[x for x in results if x["same_first_start"]]
        save_json(output/"finished.json",dict(columns=len(results),same_first_starts=len(pairs),
            paired_original_passes=sum(x["original_full_pass"] for x in pairs),
            paired_bounded_passes=sum(x["bounded_full_pass"] for x in pairs),
            all_bounded_passes=sum(x["bounded_full_pass"] for x in results),promoted=False))
        return
    if rear_idle:
        if len(results)!=len(idle_cases):
            raise ValueError("Stationary control did not attempt all sealed cases")
        save_json(output/"finished.json",dict(columns=len(results),verdicts=dict(Counter(x["verdict"] for x in results)),
            issued_policy_actions=False,training_records_written=0,promoted=False))
        return
    if endpoint_ik_baseline is not None:
        save_json(output/"finished.json",dict(columns=len(results),paired_prefixes=sum(
            bool((x["probe"] or {}).get("paired_prefix_verified")) for x in results),
            third_row_approach_executed=False,training_records_written=0,promoted=False))
        return
    if paired_latch:
        matched=[x for x in results if x["valid_pair"]]
        save_json(output/"finished.json",dict(columns=len(results),isolated_grip_loss_cases=sum(x["candidate"] is not None for x in results),
            exact_paired_columns=len(matched),recorded_losses_avoided=sum(x["avoided_recorded_loss"] for x in matched),
            latched_paired_full_passes=sum(x["latched_full_pass"] for x in matched),uses_simulator_grasp_flag=True,promoted=False))
        return
    if paired_return:
        matched=[x for x in results if x["valid_pair"]]
        save_json(output/"finished.json",dict(columns=len(results),first_retired=sum(x["baseline_first_retired"] for x in results),
            exact_paired_columns=len(matched),baseline_paired_full_passes=sum(x["baseline_full_pass"] for x in matched),
            returned_paired_full_passes=sum(x["returned_full_pass"] for x in matched),promoted=False))
        return
    save_json(output/"finished.json",dict(columns=len(results),splits=dict(Counter(x["split"] for x in results)),
        geometry_passes=sum(x["geometry_full_pass"] for x in results),
        learned_passes=sum(x["learned_full_pass"] is True for x in results) if policy is not None else None,
        promoted=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("run","rebuilt","output"):
        p.add_argument(f"--{arg}",type=Path,required=True)
    p.add_argument("--visual-anchor",type=Path)
    p.add_argument("--return-home",action="store_true")
    p.add_argument("--held-out-only",action="store_true")
    p.add_argument("--prefix-dit",type=Path)
    p.add_argument("--aligned",type=Path)
    p.add_argument("--corrective",type=Path)
    p.add_argument("--late-corrective",type=Path)
    p.add_argument("--next-row-corrective",type=Path)
    p.add_argument("--record-decoded-plans",action="store_true")
    p.add_argument("--rear-idle-comparison",type=Path)
    p.add_argument("--rear-idle-fit",type=Path)
    p.add_argument("--endpoint-ik-baseline",type=Path)
    p.add_argument("--arm-dynamics-baseline",type=Path)
    p.add_argument("--target-relative-observation",action="store_true")
    p.add_argument("--joint-velocity",action="store_true")
    p.add_argument("--gripper-transition-supervision",action="store_true")
    p.add_argument("--opening-arm-supervision",action="store_true")
    p.add_argument("--confirmed-hold-supervision",action="store_true")
    p.add_argument("--approach-launch-supervision",action="store_true")
    p.add_argument("--timing-view",type=Path)
    p.add_argument("--pose-corrective",type=Path)
    p.add_argument("--direct-return-first",action="store_true")
    p.add_argument("--paired-return-baseline",type=Path)
    p.add_argument("--paired-grip-latch-baseline",type=Path)
    main(**vars(p.parse_args()))
