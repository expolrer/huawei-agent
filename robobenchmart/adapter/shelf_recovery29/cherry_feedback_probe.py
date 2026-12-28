"""29 simulation: calibrated light-lift grasp feedback for the archived can."""

from contextlib import ExitStack
import numpy as np

import probe_disturbance as probe
from dataset_station import FINGERS, as_array, capture
from grasp_feedback import (
    assess_grasp,confirm_reobserved_follow,depth_warp_follow,load_window,motion_feedback,
    jaw_readback,sample_finger_load,temporal_motion_feedback,
)
from neighbor_impact import protect_payload_neighbors


def execute_feedback_probe(env, hold, tray, target, frame, out, frozen, asset, model, palette,
                           result, closure_summary, initial_plan, lateral):
    """Check and execute the archived can's bounded probe, then dispatch its response."""
    report=result.get("free_righting_preview",{}).get("bank_preview",{})
    proof=report.get("joint_sweep",{}).get("hypotheses",[])
    step=dict(status="lateral_not_approved",reason=report.get("status","no preview"),
              geometry_summary=[dict(status=r["status"],z=r.get("lift_m"),x=r.get("lateral_m"),reason=r.get("reason"),
                stage=r.get("failed_stage"),hypothesis=r.get("hypothesis")) for r in report.get("trials",[])])
    result["lateral_execution"]=step
    ready=(report.get("status")=="free_righting_bank_path_verified" and report.get("lateral_observation_only")
      and result.get("held_at_end") and result.get("impulse_audit",{}).get("guide_guard",{}).get("free_hold_verified")
      and len(proof)>=6 and all(row["status"]=="same_joint_turn_clear" for row in proof))
    if ready:
        p=np.asarray(report["observation_joint_path"])
        read=np.asarray(hold.joints_now(),dtype=float)
        assert np.allclose(read[4:11],report["observation_start_arm_rad"],atol=.000005,rtol=0.)
        assert np.allclose(read[11:13],report["observation_start_jaws_m"],atol=.000005,rtol=0.)
        assert p.ndim==2 and p.shape[1]==7 and 2<=len(p)<=36 and np.max(abs(p-p[0]))<.13
        from shared_exit import SharedExitCheck
        from local_righting import mesh_clearance
        checker=SharedExitCheck(env,target,frame,frozen)
        scene=checker.scene
        rail=mesh_clearance(scene,{report["guide_label"]})
        link=next(link for link in hold.robot.get_links() if link.name=="gripper_link")
        def palm():
            return np.linalg.solve(frame,np.asarray(link.pose.sp.to_transformation_matrix(),dtype=float))
        current_attachments=[np.linalg.solve(palm(),np.asarray(h["pose_slot"])) for h in report["vision_hypotheses"]]
        assert len(current_attachments)>=6
        prelift=int(report["prelift_ticks"])
        assert 1<prelift<len(p)
        guide_track=[]
        def gate(tick):
            capture(hold.env.get_obs(),out/f"feedback_lift_{tick:02}.npz",include_right_head=True)
            if tick<prelift:
                return
            g=min(float(rail(palm()@payload)) for payload in current_attachments)
            guide_track.append(dict(tick=int(tick),min_guide_gap_m=g))
            if g<(.001 if tick==prelift else .0006):
                raise RuntimeError("measured wrist does not establish guide clearance before or during lateral motion")
        probe.checked_hover_handoff(p,p[0],read[4:11],float(env.unwrapped.control_timestep))
        if hold.recorder is not None:
            hold.recorder.phase="guarded_lateral_observation"
        before=np.linalg.solve(frame,probe.measure_pose(target))
        capture(hold.env.get_obs(),out/"before_feedback_rgbd.npz",include_right_head=True)
        audit={}
        with sample_finger_load(hold.env) as lift_load, protect_payload_neighbors(hold.env,target) as neighbors:
            motion=probe.run_guarded_motion(hold,tray,target,p,grip=np.full(len(p),-1.),check_hold=True,
                                         carrying=True,strict_departure=True,contact_audit=audit,observe_step=gate)
        after=np.linalg.solve(frame,probe.measure_pose(target))
        capture(hold.env.get_obs(),out/"after_lateral_relief_rgbd.npz",include_right_head=True)
        pose=np.asarray(report["vision_hypotheses"][0]["pose_slot"])
        endpoint=dict(center_slot_m=(pose[:3,3]+.5*model.z[-1]*pose[:3,2]).tolist(),
                      signed_axis_slot=pose[:3,2].tolist())
        with ExitStack() as stack:
            files=[out/"before_feedback_rgbd.npz"]+sorted(out.glob("feedback_lift_*.npz"))
            sequence=[(i*float(hold.env.control_timestep),stack.enter_context(np.load(f,allow_pickle=False))) for i,f in enumerate(files)]
            a,b=sequence[0][1],sequence[-1][1]
            measured=temporal_motion_feedback(sequence,frame,model,endpoint,palette) if len(files)>=4 else motion_feedback(a,b,frame,model,endpoint,palette)
            warp=depth_warp_follow(a,b,frame,model,endpoint,palette)
        joints = {joint.name: joint for joint in hold.robot.get_active_joints()}
        limit = [float(as_array(joints[name].get_limits())[0, 0]) for name in FINGERS]
        jaw_at_probe = jaw_readback(hold.joints_now()[11:13], limit)
        decision=assess_grasp(closure_summary,measured,jaws=jaw_at_probe,
                              guarded_contact=bool(motion["contacts"]))
        def retry_safe():
            q=np.asarray(initial_plan["approach"]["arm_path"][0])
            envelope=[r["pose_slot"] for r in report["vision_hypotheses"]]
            return probe.retry_round_package(hold,tray,target,frame,frozen,out,asset,model,palette,measured,
                                              envelope,q,float(np.mean(lateral)))
        response=probe.apply_probe_feedback(hold,tray,target,decision,out,-1.,arm_command=p[-1],retry_checked=retry_safe)
        post={}
        frames=response.get("observation",{}).get("frames",[])
        if frames:
            post["jaws"] = jaw_readback(hold.joints_now()[11:13], limit)
            with np.load(out/"before_feedback_rgbd.npz",allow_pickle=False) as a, np.load(out/frames[-1]["file"],allow_pickle=False) as b:
                post["visual"]=motion_feedback(a,b,frame,model,endpoint,palette)
                post["warp"]=depth_warp_follow(a,b,frame,model,endpoint,palette)
                post["decision"]=assess_grasp(closure_summary,post["visual"],jaws=post["jaws"])
            with ExitStack() as stack:
                a=stack.enter_context(np.load(out/"before_feedback_rgbd.npz",allow_pickle=False))
                repeated=[depth_warp_follow(a,stack.enter_context(np.load(out/f["file"],allow_pickle=False)),
                                               frame,model,endpoint,palette) for f in frames[1:]]
            post["repeated_warps"]=repeated
            post["verified_follow"]=confirm_reobserved_follow(
                decision,closure_summary,response["observation"],repeated[-3:],jaws=post["jaws"])
        step["grasp_feedback"]=dict(closure=closure_summary,lift_force=lift_load,lift_force_window=load_window(lift_load),
                                    jaws=jaw_at_probe,visual=measured,warp=warp,decision=decision,response=response,post_observation=post,
                                    retry_executed=response["retry_executed"],release_commanded=False)
        step.update(status=motion["status"],reason=motion.get("detail"),planned_ticks=len(p),measured=motion,
                    product_guard=neighbors,contact_audit=audit,guide_from_readback=guide_track,planned_prelift_ticks=prelift,release_commanded=False,
                    independent_origin_shift_slot_m=(after[:3,3]-before[:3,3]).tolist(),
                    final_grasp=bool(np.asarray(probe.as_array(hold.env.agent.is_grasping(target))).item()))
    return result
