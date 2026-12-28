"""Train a depth DiT from replay-verified consecutive episodes, supervising the executed prefix."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from assemble_depth_grasp_cohort import validate_episode
from depth_grasp_action_encoding import ABSOLUTE, OBSERVED_RELATIVE, relative_action_scale
from depth_grasp_contract import ACTION_HORIZON, EXECUTION_CHUNK, save_json
from depth_grasp_sampler import BOUNDED_DDIM, sampling_steps
from depth_grasp_target_anchor import digest, load
from train_depth_grasp_dit import (DepthDiT, Episodes, cosine_schedule, depth_input,
                                  save_checkpoint, state_input, train_only_stats)
from train_depth_grasp_phase_bc import read_cohort
from verify_depth_grasp_lane_evidence import corrected_scene_training_gate


PROTOCOL="rebuilt_sequence_v_prediction_prefix_supervision_v1"


def denoised_from_velocity(noisy, velocity, alpha):
    return alpha.sqrt()*noisy-(1-alpha).sqrt()*velocity


def prefix_objective(predicted, clean, noise, noisy, alpha, valid, prefix=EXECUTION_CHUNK):
    desired=alpha.sqrt()*noise-(1-alpha).sqrt()*clean
    all_weights=valid[...,None]
    vel_loss=((predicted-desired).square()*all_weights).sum()/(valid.sum()*clean.shape[-1])
    restored=denoised_from_velocity(noisy,predicted,alpha)
    w=all_weights[:,:prefix]
    error=restored[:,:prefix]-clean[:,:prefix]
    prefix_loss=(F.smooth_l1_loss(error,torch.zeros_like(error),reduction="none")*w).sum()/(w.sum()*clean.shape[-1])
    return vel_loss,prefix_loss,restored


def split(run, rebuilt):
    root=run/"verified_pilot50/verified_episodes"
    _,validation=read_cohort(root)
    forbidden={(r["job"]["level"],r["job"]["column"]) for r in validation}
    protocol=rebuilt/"collection/protocol.json"
    fields=load(protocol)
    manifest=load(rebuilt/"training_manifest.json")
    finish=load(rebuilt/"finished.json")
    recorded=load(rebuilt/"collection/finished.json")
    rows=manifest["examples"]
    eligible,lanes,levels=corrected_scene_training_gate(rows,forbidden)
    if (not eligible or not finish["fitted"] or lanes!=finish["accepted_lanes"] or lanes!=recorded["verified"] or
            levels!=manifest["layer_coverage"] or fields["protocol"]!="combined_fixed_station_capture_v1" or
            fields["split_sha256"]!=digest(root/"progress.json") or
            digest(protocol)!=manifest["capture_protocol_sha256"] or
            set(map(tuple,fields["excluded_validation_columns"]))!=forbidden):
        raise ValueError("Only independently replayed complete rebuilt column sequences may train the DiT")
    for r in rows:
        p=Path(r["file"]).resolve(strict=True)
        if not p.is_relative_to((rebuilt/"collection").resolve()) or r["sha256"]!=digest(p):
            raise ValueError("Training record changed or lies outside its verified collection")
        validate_episode(r,p)
    return root,rows,validation


def run_epoch(model, loader, alpha, stats, device, seed, optim=None, *, opening_arm_supervision=False,
              confirmed_hold_supervision=False,approach_launch_supervision=False):
    model.train(optim is not None)
    rng=torch.Generator(device=device).manual_seed(seed)
    totals=np.zeros(4,dtype=float)
    counts=np.zeros(4,dtype=float)
    scale=torch.as_tensor(stats["action_std"],device=device)
    with torch.set_grad_enabled(optim is not None):
        transition_cost=transition_count=0.
        for batch in loader:
            h,w,x,clean,valid=(a.to(device) for a in batch[:5])
            t=torch.randint(len(alpha),(len(clean),),device=device,generator=rng)
            a=alpha[t,None,None]
            noise=torch.randn(clean.shape,device=device,generator=rng)
            z=a.sqrt()*clean+(1-a).sqrt()*noise
            vel,prefix,restored=prefix_objective(model(z,t,h,w,x),clean,noise,z,a,valid)
            loss=vel+prefix
            if len(batch)==6:
                selected=batch[5].to(device)
                if approach_launch_supervision:
                    from depth_grasp_approach_launch import COEFFICIENT
                    from depth_grasp_opening_supervision import arm_hold_loss
                    added,n=arm_hold_loss(restored,clean,valid,selected)
                elif opening_arm_supervision or confirmed_hold_supervision:
                    from depth_grasp_opening_supervision import COEFFICIENT, arm_hold_loss
                    added,n=arm_hold_loss(restored,clean,valid,selected)
                else:
                    from depth_grasp_transition_supervision import COEFFICIENT, transition_loss
                    added,n=transition_loss(restored,clean,valid,selected,scale[7])
                loss=loss+COEFFICIENT*added
                transition_cost+=float(added.detach())*float(n)
                transition_count+=float(n)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite rebuilt DiT loss")
            if optim is not None:
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optim.step()
            n=float(valid.sum())
            chunk=valid[:,:EXECUTION_CHUNK,None]
            m=float(chunk.sum())
            delta=(restored[:,:EXECUTION_CHUNK]-clean[:,:EXECUTION_CHUNK]).detach().abs()*scale*chunk
            totals += [float(vel.detach())*n,float(prefix.detach())*m,float(delta[...,:7].sum()),float(delta[...,7].sum())]
            counts += [n,m,7*m,m]
    report=dict(zip(("velocity_mse","executed_prefix_huber","prefix_arm_mae_rad","prefix_grip_command_mae"),
                    (totals/counts).tolist()))
    if transition_count:
        if approach_launch_supervision:
            report.update(approach_launch_arm_huber=transition_cost/transition_count,approach_launch_weight=transition_count)
        elif confirmed_hold_supervision:
            report.update(confirmed_hold_arm_huber=transition_cost/transition_count,confirmed_hold_weight=transition_count)
        elif opening_arm_supervision:
            report.update(opening_arm_huber=transition_cost/transition_count,opening_arm_weight=transition_count)
        else:
            report.update(transition_gripper_huber=transition_cost/transition_count,
                          transition_gripper_targets=int(transition_count))
    return report


class RebuiltDiTPolicy:
    def __init__(self,path,device,expected_manifest,expected_view=None,expected_corrective_view=None,
                 expected_target_observation=False,expected_joint_velocity=False,expected_late_corrective_view=None,
                 expected_next_row_view=None,expected_transition_supervision=False,expected_timing_view=None,
                 expected_pose_view=None,expected_opening_arm_sources=None,expected_confirmed_hold_sources=None,
                 expected_approach_launch_sources=None,expected_cohort=None):
        from depth_grasp_target_observation import FEATURES, TARGET_OBSERVATION

        if expected_joint_velocity and (expected_target_observation or expected_corrective_view is None):
            raise ValueError("Velocity comparison must isolate velocity on the verified corrective cohort")
        if expected_late_corrective_view is not None and (expected_corrective_view is None or
                expected_joint_velocity or expected_target_observation):
            raise ValueError("Late corrective checkpoints need both views and the unchanged observation")
        if expected_next_row_view is not None and expected_late_corrective_view is None:
            raise ValueError("A post-retirement checkpoint must preserve both original recovery views")
        if expected_timing_view is not None and (expected_view is None or expected_corrective_view is not None
                or expected_target_observation or expected_joint_velocity or expected_transition_supervision):
            raise ValueError("A timing replacement checkpoint must preserve the unaugmented aligned cohort")
        if expected_pose_view is not None and (expected_late_corrective_view is None
                or expected_transition_supervision or expected_timing_view is not None):
            raise ValueError("Pose recovery must preserve the late-corrective cohort")
        if expected_pose_view is not None and expected_next_row_view is not None and expected_cohort is None:
            raise ValueError("Combined corrective weights require the replay-verified ordered cohort")
        transition_protocol=None
        if expected_transition_supervision:
            from depth_grasp_transition_supervision import TRANSITION_SUPERVISION
            transition_protocol=TRANSITION_SUPERVISION
        velocity_protocol = None
        opening_protocol=None
        opening_coefficient=None
        if expected_opening_arm_sources is not None:
            from depth_grasp_opening_supervision import COEFFICIENT, OPENING_ARM_SUPERVISION
            opening_protocol=OPENING_ARM_SUPERVISION
            opening_coefficient=COEFFICIENT
            if (not expected_late_corrective_view or expected_next_row_view or expected_pose_view
                    or expected_transition_supervision or expected_timing_view):
                raise ValueError("Opening arm supervision requires the unchanged late recovery view")
        confirmed_protocol=confirmed_coefficient=None
        if expected_confirmed_hold_sources is not None:
            from depth_grasp_confirmed_hold_supervision import CONFIRMED_HOLD_SUPERVISION as confirmed_protocol
            from depth_grasp_opening_supervision import COEFFICIENT as confirmed_coefficient
            if expected_next_row_view is None or expected_opening_arm_sources is not None or expected_transition_supervision:
                raise ValueError("Confirmed hold requires the unchanged post-retirement cohort")
        launch_protocol=launch_coefficient=None
        if expected_approach_launch_sources is not None:
            from depth_grasp_approach_launch import APPROACH_LAUNCH_SUPERVISION as launch_protocol
            from depth_grasp_approach_launch import COEFFICIENT as launch_coefficient
            if (expected_late_corrective_view is None or any((expected_next_row_view,expected_pose_view,
                    expected_opening_arm_sources,expected_confirmed_hold_sources,expected_transition_supervision,expected_timing_view))):
                raise ValueError("Approach launch supervision requires the isolated late recovery cohort")
        velocity_width = 0
        if expected_joint_velocity:
            from depth_grasp_joint_velocity import FEATURES as velocity_width, JOINT_VELOCITY as velocity_protocol

        self.device=torch.device(device)
        p=torch.load(path,map_location=self.device,weights_only=True)
        if (p["protocol"]!=PROTOCOL or p["rebuilt_manifest_sha256"]!=expected_manifest or not p["fully_trained"]
                or p.get("aligned_training_view_sha256")!=expected_view
                or p.get("corrective_training_view_sha256")!=expected_corrective_view
                or p.get("late_corrective_training_view_sha256")!=expected_late_corrective_view
                or p.get("next_row_training_view_sha256")!=expected_next_row_view
                or p.get("gripper_transition_supervision")!=transition_protocol
                or p.get("opening_arm_supervision")!=opening_protocol
                or p.get("opening_arm_loss_coefficient")!=opening_coefficient
                or p.get("opening_arm_sources_sha256")!=expected_opening_arm_sources
                or p.get("confirmed_hold_supervision")!=confirmed_protocol
                or p.get("confirmed_hold_loss_coefficient")!=confirmed_coefficient
                or p.get("confirmed_hold_sources_sha256")!=expected_confirmed_hold_sources
                or p.get("approach_launch_supervision")!=launch_protocol
                or p.get("approach_launch_loss_coefficient")!=launch_coefficient
                or p.get("approach_launch_sources_sha256")!=expected_approach_launch_sources
                or p.get("timing_replacement_view_sha256")!=expected_timing_view
                or p.get("pose_corrective_view_sha256")!=expected_pose_view
                or p.get("target_observation_protocol")!=(TARGET_OBSERVATION if expected_target_observation else None)
                or p.get("joint_velocity_protocol")!=velocity_protocol):
            raise ValueError("Checkpoint is not the trained candidate for this exact rebuilt scene")
        if expected_cohort is not None:
            from depth_grasp_corrective_view import verify_combined_cohort
            verify_combined_cohort(p,*expected_cohort)
        self.target_observation=expected_target_observation
        self.joint_velocity=expected_joint_velocity
        width=17+(FEATURES if self.target_observation else 0)+velocity_width
        self.model=DepthDiT(state_size=width).to(self.device).eval()
        self.model.load_state_dict(p["model"])
        self.stats={k:v.to(self.device) for k,v in p["normalizer"].items()}
        self.action_encoding=p.get("action_encoding",ABSOLUTE)
        if self.action_encoding not in {ABSOLUTE, OBSERVED_RELATIVE}:
            raise ValueError("Unsupported candidate action representation")
        if (self.joint_velocity or expected_late_corrective_view is not None) and self.action_encoding!=OBSERVED_RELATIVE:
            raise ValueError("This comparison must preserve the relative-action control")
        if self.action_encoding==OBSERVED_RELATIVE and torch.count_nonzero(self.stats["action_mean"]):
            raise ValueError("Relative action normalization must preserve zero motion")
        if any(not torch.isfinite(v).all() or (k.endswith("_std") and not (v>0).all()) for k,v in self.stats.items()):
            raise ValueError("Invalid rebuilt normalization")
        if any(self.stats[k].shape!=(width,) for k in ("state_mean","state_std")):
            raise ValueError("Invalid target observation input width")
        self.alpha=cosine_schedule(self.device)
        self.steps=sampling_steps(BOUNDED_DDIM)

    def reset(self):
        pass

    @torch.inference_mode()
    def predict(self,frame,rng,*,initial_noise=None):
        h,w=[depth_input(frame,0,side)[None].to(self.device) for side in ("head","wrist")]
        additional=None
        if self.target_observation:
            from depth_grasp_target_observation import frame_features
            additional=frame_features(frame)
        elif self.joint_velocity:
            from depth_grasp_joint_velocity import frame_features
            additional=frame_features(frame)
        x=torch.from_numpy(state_input(frame,0,additional))[None].to(self.device)
        x=(x-self.stats["state_mean"])/self.stats["state_std"]
        if additional is not None and additional[-1]==0.:
            x[:,-len(additional):-1]=0.
        shape=(1,ACTION_HORIZON,8)
        if initial_noise is None:
            z=torch.randn(shape,device=self.device,generator=rng)
        else:
            if (initial_noise.shape!=shape or initial_noise.device!=self.device
                    or initial_noise.dtype!=torch.float32 or not torch.isfinite(initial_noise).all()):
                raise ValueError("Invalid explicit DDIM noise")
            z=initial_noise
        for i,t in enumerate(self.steps):
            a=self.alpha[t]
            v=self.model(z,torch.tensor([t],device=self.device),h,w,x)
            clean=denoised_from_velocity(z,v,a).clamp(-BOUNDED_DDIM["normalized_clean_clip"],BOUNDED_DDIM["normalized_clean_clip"])
            if i+1==len(self.steps):
                z=clean
                break
            noise=(z-a.sqrt()*clean)/(1-a).sqrt()
            after=self.alpha[self.steps[i+1]]
            z=after.sqrt()*clean+(1-after).sqrt()*noise
        result=z[0]*self.stats["action_std"]+self.stats["action_mean"]
        if self.action_encoding==OBSERVED_RELATIVE:
            q=torch.as_tensor(frame["state"][0,:7],dtype=result.dtype,device=self.device)
            result[:,:7]+=q
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite depth DiT action")
        return result.cpu().numpy()


def main(run,rebuilt,output,epochs=16,device="cuda",aligned=None,residual_arm=False,corrective=None,
         target_relative_observation=False,joint_velocity=False,late_corrective=None,next_row_corrective=None,
         gripper_transition_supervision=False,timing_view=None,pose_corrective=None,opening_arm_supervision=False,
         confirmed_hold_supervision=False,approach_launch_supervision=False):
    if epochs<1:
        raise ValueError("Need a positive number of whole epochs")
    if joint_velocity and (aligned is None or corrective is None or not residual_arm or target_relative_observation):
        raise ValueError("Velocity comparison needs the same aligned, corrective relative-action cohort")
    if late_corrective is not None and (corrective is None or joint_velocity or target_relative_observation):
        raise ValueError("Late recovery is an added data view, not a replacement or observation intervention")
    if next_row_corrective is not None and late_corrective is None:
        raise ValueError("Next-row examples append to the unchanged late corrective cohort")
    if gripper_transition_supervision and (late_corrective is None or next_row_corrective is not None
            or not residual_arm or aligned is None):
        raise ValueError("Transition-supervision comparison requires the fixed late-corrective cohort")
    if timing_view is not None and (aligned is None or not residual_arm or any((corrective,late_corrective,
            next_row_corrective,target_relative_observation,joint_velocity,gripper_transition_supervision))):
        raise ValueError("Timing replacement must be the only change to the aligned relative-action baseline")
    if pose_corrective is not None and (late_corrective is None or any((timing_view,
            joint_velocity,target_relative_observation,gripper_transition_supervision))):
        raise ValueError("Pose recovery is an independent late-corrective data augmentation")
    if opening_arm_supervision and (not (aligned and corrective and late_corrective and residual_arm)
            or any((next_row_corrective,target_relative_observation,joint_velocity,gripper_transition_supervision,
                    timing_view,pose_corrective))):
        raise ValueError("Opening arm supervision must isolate the auxiliary loss on the fixed late cohort")
    if confirmed_hold_supervision and (not all((aligned,corrective,late_corrective,next_row_corrective,residual_arm))
            or any((opening_arm_supervision,gripper_transition_supervision,timing_view,pose_corrective,
                    target_relative_observation,joint_velocity))):
        raise ValueError("Confirmed hold must isolate its loss on the unchanged post-retirement cohort")
    if approach_launch_supervision and (not all((aligned,corrective,late_corrective,residual_arm))
            or any((opening_arm_supervision,confirmed_hold_supervision,next_row_corrective,target_relative_observation,
                    joint_velocity,gripper_transition_supervision,timing_view,pose_corrective))):
        raise ValueError("Approach launch requires the unchanged late corrective cohort and objective isolation")
    root,train,val=split(run,rebuilt)
    view_sha=None
    corrective_sha=None
    late_sha=None
    next_sha=None
    timing_sha=None
    pose_sha=None
    if aligned is not None:
        from align_depth_grasp_opening import read_aligned
        train,view_sha=read_aligned(rebuilt,train,aligned)
        for r in train:
            validate_episode(r,Path(r["file"]))
    if timing_view is not None:
        from capture_depth_grasp_timing_view import read_view
        train,timing_sha=read_view(rebuilt,train,val,timing_view)
    base=train
    extra=[]
    if corrective is not None:
        from depth_grasp_corrective_view import read_recovery_views
        if aligned is None or not residual_arm:
            raise ValueError("Corrective training requires opening-aligned base data and relative arm actions")
        extra,corrective_sha,late_sha=read_recovery_views(rebuilt,train,val,corrective,late_corrective)
        for row in extra:
            validate_episode(row,Path(row["file"]))
        train=train+extra
    if pose_corrective is not None or next_row_corrective is not None:
        from depth_grasp_corrective_view import read_supplemental_views
        suffix,next_sha,pose,pose_sha=read_supplemental_views(
            rebuilt,base,val,extra,next_root=next_row_corrective,pose_root=pose_corrective)
        for row in pose:
            validate_episode(row,Path(row["file"]))
        train=train+suffix+pose
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device=torch.device(device)
    target_features=None
    state_width=17
    if target_relative_observation:
        if aligned is None or not residual_arm or corrective is not None:
            raise ValueError("Target observation comparison needs the same aligned, unaugmented relative-action cohort")
        from depth_grasp_target_observation import FEATURES, TARGET_OBSERVATION, load_episode_features
        target_features=load_episode_features(root,train+val)
        state_width+=FEATURES
    elif joint_velocity:
        from depth_grasp_joint_velocity import FEATURES, JOINT_VELOCITY, load_episode_features
        target_features=load_episode_features(root,train+val)
        state_width+=FEATURES
    stats=train_only_stats(root,train,target_features=target_features)
    encoding=OBSERVED_RELATIVE if residual_arm else ABSOLUTE
    if residual_arm:
        def recorded_actions():
            for row in train:
                with np.load(root/row["file"],allow_pickle=False) as f:
                    yield f["state"],f["action"]
        stats["action_std"]=relative_action_scale(recorded_actions(),BOUNDED_DDIM["normalized_clean_clip"])
        stats["action_mean"]=np.zeros(8,dtype=np.float32)
    alpha=cosine_schedule(device)
    rng=torch.Generator()
    training_data=Episodes(root,train,stats,action_encoding=encoding,target_features=target_features)
    if gripper_transition_supervision:
        from depth_grasp_transition_supervision import COEFFICIENT, TRANSITION_SUPERVISION, TransitionView
        training_data=TransitionView(training_data,root,train)
    elif opening_arm_supervision:
        from depth_grasp_opening_supervision import COEFFICIENT, OPENING_ARM_SUPERVISION, OpeningArmView
        training_data=OpeningArmView(training_data,root,train,base)
    elif confirmed_hold_supervision:
        from depth_grasp_confirmed_hold_supervision import CONFIRMED_HOLD_SUPERVISION, ConfirmedHoldView, cohort_sources
        from depth_grasp_opening_supervision import COEFFICIENT
        hold_receipt=cohort_sources(rebuilt,base,extra,suffix,corrective,late_corrective,next_row_corrective)
        training_data=ConfirmedHoldView(training_data,train,hold_receipt)
    elif approach_launch_supervision:
        from depth_grasp_approach_launch import APPROACH_LAUNCH_SUPERVISION, COEFFICIENT, ApproachLaunchView
        training_data=ApproachLaunchView(training_data,train)
    training=torch.utils.data.DataLoader(training_data,batch_size=16,shuffle=True,generator=rng)
    held=torch.utils.data.DataLoader(Episodes(root,val,stats,action_encoding=encoding,target_features=target_features),batch_size=16)
    model=DepthDiT(state_size=state_width).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    output.mkdir()
    contract=dict(protocol=PROTOCOL,rebuilt_manifest_sha256=digest(rebuilt/"training_manifest.json"),
        aligned_training_view_sha256=view_sha,
        action_encoding=encoding,
        training_episode_ids=[r["job"]["id"] for r in train],validation_episode_ids=[r["job"]["id"] for r in val],
        executed_supervision_steps=EXECUTION_CHUNK,normalization_train_only=True,
        original_validation_domain_diagnostic_only=True,hardware_deployment_ready=False)
    if corrective_sha is not None:
        contract["corrective_training_view_sha256"]=corrective_sha
        contract["corrective_training_episodes"]=len(extra)
    if late_sha is not None:
        from depth_grasp_recovery_prefix import LATE_EPISODE_OFFSET
        contract["late_corrective_training_view_sha256"]=late_sha
        contract["late_corrective_training_episodes"]=sum(r["job"]["id"]>=LATE_EPISODE_OFFSET for r in extra)
    if next_sha is not None:
        contract["next_row_training_view_sha256"]=next_sha
        contract["next_row_training_episodes"]=len(suffix)
    if timing_sha is not None:
        contract["timing_replacement_view_sha256"]=timing_sha
    if pose_sha is not None:
        contract.update(pose_corrective_view_sha256=pose_sha,pose_corrective_episodes=len(pose))
    if gripper_transition_supervision:
        contract.update(gripper_transition_supervision=TRANSITION_SUPERVISION,
            gripper_transition_loss_coefficient=COEFFICIENT)
        save_json(output/"gripper_transition_sources.json",training_data.receipt)
        contract["gripper_transition_sources_sha256"]=digest(output/"gripper_transition_sources.json")
    elif opening_arm_supervision:
        contract.update(opening_arm_supervision=OPENING_ARM_SUPERVISION,opening_arm_loss_coefficient=COEFFICIENT)
        save_json(output/"opening_arm_sources.json",training_data.receipt)
        contract["opening_arm_sources_sha256"]=digest(output/"opening_arm_sources.json")
    elif confirmed_hold_supervision:
        contract.update(confirmed_hold_supervision=CONFIRMED_HOLD_SUPERVISION,confirmed_hold_loss_coefficient=COEFFICIENT)
        save_json(output/"confirmed_hold_sources.json",hold_receipt)
        contract["confirmed_hold_sources_sha256"]=digest(output/"confirmed_hold_sources.json")
    elif approach_launch_supervision:
        contract.update(approach_launch_supervision=APPROACH_LAUNCH_SUPERVISION,approach_launch_loss_coefficient=COEFFICIENT)
        save_json(output/"approach_launch_sources.json",training_data.receipt)
        contract["approach_launch_sources_sha256"]=digest(output/"approach_launch_sources.json")
    if target_relative_observation:
        contract["target_observation_protocol"]=TARGET_OBSERVATION
        contract["state_width"]=state_width
        contract["target_observation_initialization"]="same_seed_original_weights_zero_extra_columns_v1"
    elif joint_velocity:
        contract["joint_velocity_protocol"]=JOINT_VELOCITY
        contract["state_width"]=state_width
        contract["joint_velocity_initialization"]="same_seed_original_weights_zero_extra_columns_v1"
    save_json(output/"protocol.json",contract)
    history=[]
    for epoch in range(1,epochs+1):
        rng.manual_seed(42+epoch)
        fit=run_epoch(model,training,alpha,stats,device,42+epoch,optim,
                      opening_arm_supervision=opening_arm_supervision,
                      confirmed_hold_supervision=confirmed_hold_supervision,
                      approach_launch_supervision=approach_launch_supervision)
        validation=run_epoch(model,held,alpha,stats,device,1337)
        history.append(dict(epoch=epoch,train=fit,archived_validation=validation))
        save_checkpoint(dict(**contract,epoch=epoch,fully_trained=epoch==epochs,model=model.state_dict(),
            optimizer=optim.state_dict(),normalizer={k:torch.from_numpy(v) for k,v in stats.items()}),output/"latest.pt")
        save_json(output/"metrics.json",history)
        print(json.dumps(history[-1]),flush=True)
    save_json(output/"finished.json",dict(epochs=epochs,candidate_sha256=digest(output/"latest.pt"),
        optimizer_updates=len(training)*epochs,promoted=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("run","rebuilt","output"):
        p.add_argument(f"--{arg}",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=16)
    p.add_argument("--device",default="cuda")
    p.add_argument("--aligned",type=Path)
    p.add_argument("--residual-arm",action="store_true")
    p.add_argument("--corrective",type=Path)
    p.add_argument("--late-corrective",type=Path)
    p.add_argument("--next-row-corrective",type=Path)
    p.add_argument("--target-relative-observation",action="store_true")
    p.add_argument("--joint-velocity",action="store_true")
    p.add_argument("--gripper-transition-supervision",action="store_true")
    p.add_argument("--opening-arm-supervision",action="store_true")
    p.add_argument("--confirmed-hold-supervision",action="store_true")
    p.add_argument("--approach-launch-supervision",action="store_true")
    p.add_argument("--timing-view",type=Path)
    p.add_argument("--pose-corrective",type=Path)
    main(**vars(p.parse_args()))
