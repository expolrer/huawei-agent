"""Check whether fitted policies follow an actual expert correction on its observation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from align_depth_grasp_opening import read_aligned
from audit_depth_grasp_late_recovery import read_limits
from audit_depth_grasp_teacher_feedback import LATE_APPROACH_SEEDS, rate_limited
from depth_grasp_action_encoding import OBSERVED_RELATIVE
from depth_grasp_approach_launch import APPROACH_LAUNCH_SUPERVISION, COEFFICIENT, MIN_EXPERT_STEP_RAD, motion_window, sources
from depth_grasp_contract import ACTION_HORIZON, EXECUTION_CHUNK
from depth_grasp_corrective_view import read_pose_view, read_recovery_views
from depth_grasp_sampler import BOUNDED_DDIM
from depth_grasp_target_anchor import digest, load
from depth_grasp_transition_supervision import TRANSITION_SUPERVISION
from train_depth_grasp_dit import depth_input, state_input
from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy, split


PAIRED_SEEDS = (3200, 3201, 3202, 3203)
ALL_ROWS_SEEDS = (3300, 3301)
MODEL_INPUTS = {"state", "slot_in_arm", "head_mask", "head_depth_fused_mm", "head_valid_raw",
                "head_valid_fused", "wrist_depth_fused_mm", "wrist_valid_raw", "wrist_valid_fused"}


def executed_arm(prediction, previous, reference, limits):
    n = EXECUTION_CHUNK
    raw = np.asarray(prediction, dtype=float)
    if (raw.ndim != 2 or raw.shape[0] < n or raw.shape[1] != 8 or not np.isfinite(raw).all()
            or reference.shape != (n, 8) or previous.shape != (7,) or limits.shape != (7, 2)
            or not np.isfinite(reference).all() or not np.isfinite(previous).all() or not np.isfinite(limits).all()):
        raise ValueError("Expected finite eight-axis commands and seven joint limits")
    return raw[:n],rate_limited(np.clip(raw[:n, :7], limits[:, 0], limits[:, 1]), previous)


def correction_components(prediction, previous, reference, limits):
    raw,commanded=executed_arm(prediction,previous,reference,limits)
    wanted = np.asarray(reference[-1, :7] - previous, dtype=float)
    actual = np.asarray(commanded[-1] - previous, dtype=float)
    norm2 = float(wanted @ wanted)
    if norm2 < MIN_EXPERT_STEP_RAD**2:
        raise ValueError("Correction direction needs an unambiguous nontrivial displacement")
    ratio = float(actual @ wanted / norm2)
    return dict(along_teacher_fraction=ratio, perpendicular_rad=float(np.linalg.norm(actual - wanted * ratio)),
                expert_end_motion_rad=float(np.sqrt(norm2)),
                command_mae_rad=float(np.abs(commanded - reference[:, :7]).mean()),
                strong_close_ticks=int(np.count_nonzero(raw[:, 7] < -.5)))


def prelaunch_components(prediction, previous, reference, limits, later_direction):
    """Subtract the exact earlier motion before scoring premature progress along the next block."""
    raw,commanded=executed_arm(prediction,previous,reference,limits)
    direction=np.asarray(later_direction,dtype=float)
    norm=float(np.linalg.norm(direction))
    if direction.shape!=(7,) or not np.isfinite(norm) or norm<MIN_EXPERT_STEP_RAD:
        raise ValueError("Expected a nontrivial later launch direction")
    difference=commanded-reference[:,:7]
    projection=difference@direction/(norm*norm)
    return dict(peak_premature_launch_fraction=max(0.,float(projection.max())),
                terminal_premature_launch_fraction=float(projection[-1]),
                peak_excess_joint_distance_rad=float(np.linalg.norm(difference,axis=1).max()),
                reference_excursion_rad=float(np.linalg.norm(reference[:,:7]-previous,axis=1).max()),
                predicted_excursion_rad=float(np.linalg.norm(commanded-previous,axis=1).max()),
                strong_close_ticks=int(np.count_nonzero(raw[:,7]<-.5)))


def reference_support(frame, previous, prefix, limits, scale):
    """Check whether the recorded C6 reference is expressible before considering prediction error."""
    anchor=np.asarray(frame["state"][0,:7],dtype=float)
    scale=np.asarray(scale,dtype=float)[:7]
    reference=prefix[:,:7]
    if scale.shape!=(7,) or not np.isfinite(scale).all() or (scale<=0).any():
        raise ValueError("Invalid checkpoint arm action scale")
    normalized=np.abs((reference-anchor)/scale)
    bounded=np.clip(reference,limits[:,0],limits[:,1])
    executable=rate_limited(bounded,previous)
    return dict(maximum_normalized_target=float(normalized.max()),
                clipped_reference_ticks=int(np.count_nonzero(np.any(normalized>BOUNDED_DDIM["normalized_clean_clip"]+1e-5,axis=1))),
                rate_or_joint_limited_ticks=int(np.count_nonzero(np.any(np.abs(executable-reference)>2e-6,axis=1))),
                maximum_executor_difference_rad=float(np.abs(executable-reference).max()))


def launch_observation_contrast(source, start):
    """Compare recorded model inputs before and at onset; do not infer a gate from them."""
    n=EXECUTION_CHUNK
    if not n<=start<=len(source["action"])-n:
        raise ValueError("Need whole pre-launch and launch blocks")
    times=(start-n,start-1,start)
    states=[state_input(source,i) for i in times]
    cameras={side:[depth_input(source,i,side).numpy() for i in times] for side in ("head","wrist")}
    output=[]
    action=source["action"][:, :7].astype(np.float64)
    for idx,before in enumerate(times[:-1]):
        state_delta=np.abs(states[-1]-states[idx])
        values=dict(before_frame=before,maximum_joint_delta_rad=float(state_delta[:7].max()),
                    gripper_change_mm=float(1000*(states[-1][7]-states[idx][7])),
                    slot_encoded_changes=int(np.count_nonzero(state_delta[8:])),
                    same_state=not np.any(state_delta))
        for side,encoded in cameras.items():
            delta=np.abs(encoded[-1]-encoded[idx])
            values[side]=dict(depth_mean_difference_mm=float(delta[0].mean()*1000),
                              changed_depth_pixels=int(np.count_nonzero(delta[0])),
                              changed_input_elements=int(np.count_nonzero(delta)))
        output.append(values)
    return dict(first_step=start,inputs=output,previous_block_arm_excursion_rad=float(
        np.linalg.norm(action[start-n:start]-action[start-n],axis=1).max()),
        launch_block_net_arm_rad=float(np.linalg.norm(action[start+n-1]-action[start-1])))


def mean_arm_commands(a, b):
    """Combine raw arm predictions before rate/position clipping, preserving the first gripper."""
    a,b=(np.asarray(x,dtype=float) for x in (a,b))
    if (a.shape!=(ACTION_HORIZON,8) or b.shape!=a.shape
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Expected two finite decoded horizons")
    result=a.copy()
    result[:,:7]=(a[:,:7]+b[:,:7])*.5
    return result


def compare_paired_noise(policy, frame, previous, prefix, limits, seed):
    noise=torch.randn((1,ACTION_HORIZON,8),generator=torch.Generator("cpu").manual_seed(seed))
    a,b=(policy.predict(frame,None,initial_noise=z) for z in (noise,-noise))
    mean=mean_arm_commands(a,b)
    return {name:correction_components(prediction,previous,prefix,limits)
            for name,prediction in (("single",a),("negative_noise",b),("mean_arm",mean))}


def select_scored_motion(source, handoff_ticks):
    if handoff_ticks<0 or handoff_ticks+2*EXECUTION_CHUNK>len(source["action"]):
        raise ValueError("Invalid verified handoff duration for approach comparison")
    selected=motion_window(source["action"][handoff_ticks:],source["phase"][handoff_ticks:])
    if selected is None:
        return None
    start,previous,prefix=selected
    return start+handoff_ticks,previous,prefix


def audit(run, rebuilt, aligned, early, late, fits, urdf, paired_noise=False, all_rows=False, support_only=False,
          observation_contrast=False, before_launch=False, pose=None):
    if all_rows and paired_noise:
        raise ValueError("Use the preregistered all-row seeds separately from the paired-noise probe")
    if before_launch and (not all_rows or paired_noise or support_only):
        raise ValueError("Pre-launch scores require all rows and the ordinary fixed noise probe")
    if pose is not None and (not all_rows or paired_noise):
        raise ValueError("Pose augmentation needs the fixed all-row comparison")
    seeds=ALL_ROWS_SEEDS if all_rows else PAIRED_SEEDS if paired_noise else LATE_APPROACH_SEEDS
    torch.set_num_threads(1)
    _, original, validation = split(run, rebuilt)
    base, aligned_sha = read_aligned(rebuilt, original, aligned)
    extra, early_sha, late_sha = read_recovery_views(rebuilt, base, validation, early, late)
    base_sha = digest(rebuilt/"training_manifest.json")
    ids = [x["job"]["id"] for x in base+extra]
    held = [x["job"]["id"] for x in validation]
    protocol = dict(training_episode_ids=ids, validation_episode_ids=held,
                    rebuilt_manifest_sha256=base_sha, aligned_training_view_sha256=aligned_sha,
                    corrective_training_view_sha256=early_sha, late_corrective_training_view_sha256=late_sha,
                    action_encoding=OBSERVED_RELATIVE, executed_supervision_steps=EXECUTION_CHUNK)
    if set(ids) & set(held) or len(fits) != 2 or fits[0] == fits[1]:
        raise ValueError("Need two distinct fits with the identical isolated split")
    pose_rows,pose_sha,handoff=[],None,{}
    if pose is not None:
        pose_rows,pose_sha=read_pose_view(rebuilt,base,validation,pose,base+extra+validation)
        handoff={x["recordings"][0]["job"]["id"]:x["replayed_first_handoff"]["prefix_frames"]
                 for x in load(pose/"summary.json") if x["accepted"]}
        if set(handoff)!={x["job"]["id"] for x in pose_rows if x["job"]["row"]==1}:
            raise ValueError("Missing certified handoff durations for the new first-row recordings")
    loaded = []
    seen_sizes=[]
    for index,root in enumerate(fits):
        p, f = (load(root/name) for name in ("protocol.json", "finished.json"))
        sha = digest(root/"latest.pt")
        transition = p.get("gripper_transition_supervision")
        added=pose_rows if index==1 else []
        expected=dict(protocol,training_episode_ids=ids+[r["job"]["id"] for r in added],
                      pose_corrective_view_sha256=pose_sha if added else None)
        if (any(p.get(k) != v for k, v in expected.items()) or f["epochs"] != 16 or f["optimizer_updates"] <= 0
                or f["promoted"] or f["candidate_sha256"] != sha or transition not in (None, TRANSITION_SUPERVISION)):
            raise ValueError("Fit is not bound to these three verified expert training views")
        extra_policy_args={}
        if pose_rows:
            frames=sum(r["frames"] for r in base+extra+added)
            if (transition is not None or p.get("approach_launch_supervision") is not None
                    or f["optimizer_updates"]!=16*((frames+15)//16)):
                raise ValueError("Pose comparison may differ only by the verified data additions and their batch count")
            if added:
                extra_policy_args["expected_pose_view"]=pose_sha
        if p.get("approach_launch_supervision") is not None:
            receipt_path=root/"approach_launch_sources.json"
            receipt_sha=digest(receipt_path)
            checked,_=sources(base+extra)
            if (transition is not None or p["approach_launch_supervision"]!=APPROACH_LAUNCH_SUPERVISION
                    or p.get("approach_launch_loss_coefficient")!=COEFFICIENT
                    or p.get("approach_launch_sources_sha256")!=receipt_sha or load(receipt_path)!=checked):
                raise ValueError("Fit is not bound to the exact approach-launch label receipt")
            extra_policy_args["expected_approach_launch_sources"]=receipt_sha
        loaded.append((sha, f["optimizer_updates"], RebuiltDiTPolicy(root/"latest.pt", "cpu", base_sha, aligned_sha,
                      expected_corrective_view=early_sha, expected_late_corrective_view=late_sha,
                      expected_transition_supervision=transition is not None, **extra_policy_args)))
        seen_sizes.append(len(expected["training_episode_ids"]))
    if loaded[0][0] == loaded[1][0] or (not pose_rows and loaded[0][1] != loaded[1][1]):
        raise ValueError("Expected distinct weights and matching update counts for identical training sets")

    windows = []
    for record in base+extra+pose_rows:
        j = record["job"]
        if j["row"] != 1 and not all_rows:
            continue
        file = Path(record["file"])
        if digest(file) != record["sha256"]:
            raise ValueError("Expert recording changed")
        with np.load(file, allow_pickle=False) as source:
            skip=handoff.get(j["id"],0)
            selected=select_scored_motion(source,skip)
            row = dict(sku=j["sku"], episode=j["id"], row=j["row"], source="late" if file.is_relative_to(late) else
                       "early" if file.is_relative_to(early) else
                       "pose" if pose is not None and file.is_relative_to(pose) else "original", scores=[],
                       excluded_brake_settle_ticks=skip)
            windows.append(row)
            if selected is None:
                continue
            start, previous, prefix = selected
            obs_frame=start
            if before_launch:
                obs_frame=start-EXECUTION_CHUNK
                if obs_frame<=0 or np.any(source["phase"][obs_frame:start]!=0):
                    raise ValueError("Need a guarded pre-contact block and its previous recorded command")
                later_direction=prefix[-1,:7]-previous
                commands=source["action"]
                previous,prefix=commands[obs_frame-1,:7],commands[obs_frame:start]
            if observation_contrast:
                packed={key:source[key] for key in MODEL_INPUTS|{"action"}}
                row["launch_observation_contrast"]=launch_observation_contrast(packed,start)
                frame={key:packed[key][obs_frame:obs_frame+1].copy() for key in MODEL_INPUTS}
            else:
                frame={key:source[key][obs_frame:obs_frame+1].copy() for key in MODEL_INPUTS}
        limits = read_limits(urdf, record["joint_names"])
        row["frame"] = obs_frame
        row["onset_frame"] = start
        row["support"]=[]
        for sha, _, policy in loaded:
            row["support"].append(dict(sha=sha,**reference_support(frame,previous,prefix,limits,
                                                                     policy.stats["action_std"].detach().cpu().numpy())))
            if support_only:
                continue
            for seed in seeds:
                if paired_noise:
                    score=compare_paired_noise(policy,frame,previous,prefix,limits,seed)
                else:
                    command=policy.predict(frame,torch.Generator("cpu").manual_seed(seed))
                    if before_launch:
                        score=prelaunch_components(command,previous,prefix,limits,later_direction)
                    else:
                        score=correction_components(command,previous,prefix,limits)
                row["scores"].append(dict(sha=sha,seed=seed,**score))
    return dict(train=len(ids), held_out=len(held), fits=[item[0] for item in loaded], windows=windows,
                fit_training_sizes=seen_sizes,fit_optimizer_updates=[x[1] for x in loaded],pose_view_sha256=pose_sha,
                urdf_sha256=digest(urdf), new_commands_executed=0,paired_noise=paired_noise,
                all_rows=all_rows,seeds=() if support_only else seeds,support_only=support_only,before_launch=before_launch)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "rebuilt", "aligned", "early", "late", "urdf"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--fits", nargs=2, type=Path, required=True)
    p.add_argument("--paired-noise",action="store_true",help="Run fixed opposite-noise arm-only averaging probe")
    p.add_argument("--all-rows",action="store_true",help="Check all three recorded approach starts with fixed fresh seeds")
    p.add_argument("--support-only",action="store_true",help="Check whether the reference fits the active bounds without inference")
    p.add_argument("--observation-contrast",action="store_true",help="Compare recorded inputs before and at the approach launch")
    p.add_argument("--before-launch",action="store_true",help="Score the previous block for premature predicted motion")
    p.add_argument("--pose",type=Path,help="Compare the original fit with a verified pose-augmented fit on both sets of inputs")
    print(json.dumps(audit(**vars(p.parse_args())), indent=2))
