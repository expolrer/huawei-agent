"""Use a learned visual endpoint with collision-checked IK, not raw joint extrapolation."""

import signal

import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_target_anchor import world_goal
from diagnose_depth_grasp_arrival import planner_for
from diagnose_depth_grasp_corridor import learned_goal, repair_approach, rollout_repair


class AnchoredPick:
    def __init__(self, approach_policy, checkpoint):
        self.orientation_policy=approach_policy
        with np.load(checkpoint,allow_pickle=False) as f:
            if f["protocol"].item()!="fixed_scene_visual_anchor_v1":
                raise ValueError("Unexpected visual anchor weights")
            self.offset_model={k:f[k] for k in ("center","scale","features","mean","weights")}
        m=self.offset_model
        if (m["center"].shape!=(3,) or m["scale"].shape!=(3,) or m["mean"].shape!=(3,) or
                m["features"].ndim!=2 or m["features"].shape[1]!=3 or m["weights"].shape!=m["features"].shape or
                not all(np.isfinite(v).all() for v in m.values()) or not (m["scale"]>0.).all()):
            raise ValueError("Invalid learned offset calibration")

    def __call__(self, env, actors, origin):
        obs,target,shelf,slot,body,arrival,job=actors
        attempts=[]
        with sim.Capture(env,obs,target,shelf,slot,retain_frames=False,body_target=body) as cap:
            cap.origin=origin.copy()
            cap.strict_preparation=True
            cap.register_rear(job)
            actual=sim.collect.arm_state(cap.unwrapped,cap.joint_names)
            frame=cap.read(np.r_[actual,cap.body,0.,0.])
            try:
                anchor=world_goal(self.offset_model,frame["head_depth_raw_mm"],frame["head_mask"],
                                  frame["head_intrinsic_cv"],frame["head_cam2world_gl"])
            except ValueError as exc:
                raise sim.Rejected(str(exc)) from exc
            planner=planner_for(env)
            arm,opening,legacy_endpoint,q=learned_goal(cap,self.orientation_policy,planner)
            blocked=sim.check_opening_clearance(cap,planner,opening)
            if blocked is not None:
                raise sim.Rejected("Unsafe opening before visually anchored insertion: "+str(blocked))
            for _ in range(15):
                cap.tick(arm,opening)
            signal.alarm(120)
            try:
                goal,entry,insertion=repair_approach(cap,planner,anchor,q,attempts,
                                                     retime_budget=430,close_clearance_m=.003)
            finally:
                signal.alarm(0)
            if len(cap.events)+len(entry)+len(insertion)+48>=600:
                raise sim.Rejected("Anchored approach leaves insufficient guarded exit budget")
            next_actors=(cap.obs,target,shelf,slot,body,arrival,job)
            preparation=cap.trace.copy()
        result=rollout_repair(env,next_actors,self.orientation_policy,attempts,
                             preplanned=(opening,legacy_endpoint,goal,entry,insertion),
                             guard_origin=origin,close_clearance_m=.003)
        result.update(preparation_trace=preparation,visual_anchor_world_m=anchor.tolist(),
                      visual_anchor_to_legacy_endpoint_m=float(np.linalg.norm(anchor-legacy_endpoint)),
                      anchored_plan_attempts=attempts,geometry_assisted=True)
        return result
