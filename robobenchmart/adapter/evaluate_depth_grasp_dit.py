"""Build all-slot coverage and run guarded simulator evaluation for the depth DiT."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from depth_grasp_contract import ACTION_HORIZON, EXECUTION_CHUNK, SCENE_ROOT, save_json
from train_depth_grasp_dit import DepthDiT, cosine_schedule, depth_input, state_input

PROTOCOL="depth_grasp_exit_all_slots_oracle_v1"
SMOKE_PROTOCOL="depth_grasp_exit_three_layers_preflight_v1"
BASE_HOLD_PROTOCOL="depth_grasp_exit_all_slots_oracle_base_hold_v2"
BASE_HOLD_SMOKE_PROTOCOL="depth_grasp_exit_three_layers_preflight_base_hold_v2"
# Lateral (m), standoff (m), yaw (deg), lift (m) in the rack frame.
ERROR_GRID=[
    [0.,0.,0.,0.],
    [-.012,-.015,-1.,-.008],
    [.012,-.015,1.,.008],
    [-.012,.015,1.,.008],
    [.012,.015,-1.,-.008],
]

def build_manifest(scene,base_hold=False):
    records=scene["placement_records"]
    if scene["status"]!="placement_verified" or len(records)!=108:
        raise ValueError("Expected the verified 108-slot shelf")
    by_slot={(x["level"],x["column"],x["row"]):x for x in records}
    expected={(l,c,r) for l in (2,3,4) for c in range(1,13) for r in (1,2,3)}
    if set(by_slot)!=expected or len({x["actor"] for x in records})!=108:
        raise ValueError("Missing or ambiguous instance")
    sku_counts=Counter(r["sku"] for r in records)
    if len(sku_counts)!=36 or set(sku_counts.values())!={3}:
        raise ValueError("Unexpected SKU coverage")
    jobs=[]
    for slot,x in sorted(by_slot.items()):
        level,col,row=slot
        exposed=[by_slot[level,col,i]["actor"] for i in range(1,row)]
        if any(by_slot[level,col,i]["sku"]!=x["sku"] for i in (1,2,3)):
            raise ValueError("SKU changes within a lane")
        for lateral,standoff,yaw,lift in ERROR_GRID:
            i=len(jobs)
            jobs.append(dict(x,id=i,geometry="upright_round",errors=[lateral,standoff,float(np.deg2rad(yaw)),lift],
                             rollout_seed=180000+i,removed_front_actors=exposed))
    manifest=dict(protocol=PROTOCOL,scope="simulator_only",scene_root=SCENE_ROOT,geometry="upright_round",
        input=dict(observation_frames=1,head=["depth_fused_m","valid_raw","valid_fused","target_mask"],
                   wrist=["depth_fused_m","valid_raw","valid_fused"],control_hz=20),
        control=dict(horizon=ACTION_HORIZON,chunk=EXECUTION_CHUNK,max_steps=600,mask_source="simulator_instance_GT",
                     require_consecutive_holds=6,clearance_m=.017,placement_enabled=False),
        checkpoint_required=dict(smoke_only=False,train_episode_count=41,validation_episode_count=9),
        products=36,slots=108,errors_per_slot=len(ERROR_GRID),episodes=len(jobs),jobs=jobs)
    if base_hold:
        from depth_grasp_base_hold import BASE_HOLD
        manifest["protocol"]=BASE_HOLD_PROTOCOL
        manifest["control"]["base_hold"]=BASE_HOLD
    return manifest

def select_preflight(manifest):
    """Use one fixed nominal case from each level, outside formal evaluation."""
    jobs=[next(job for job in manifest["jobs"] if
               (job["level"],job["column"],job["row"])==(level,1,1)
               and not any(job["errors"])) for level in (2,3,4)]
    protocol=BASE_HOLD_SMOKE_PROTOCOL if manifest["protocol"]==BASE_HOLD_PROTOCOL else SMOKE_PROTOCOL
    return dict(manifest,protocol=protocol,jobs=jobs,products=len({j["sku"] for j in jobs}),
                slots=3,episodes=3,errors_per_slot=1)

def read_completed(path,jobs):
    """Reject results from another run, duplicates, holes, and torn writes."""
    fields=("actor","sku","level","column","row")
    if not path.is_file():
        return []
    rows=[]
    with path.open(encoding="utf-8") as stream:
        for index,line in enumerate(stream):
            if index>=len(jobs) or not line.endswith("\n"):
                raise ValueError(f"Invalid results journal at line {index+1}")
            row=json.loads(line)
            job=jobs[index]
            if row.get("job_id")!=job["id"] or any(row.get(f)!=job[f] for f in fields):
                raise ValueError(f"Result does not match planned job at line {index+1}")
            if row.get("end_reason") not in ("held_clear","guard_rejected","timeout","fixture_setup_rejected"):
                raise ValueError(f"Result has no terminal outcome at line {index+1}")
            rows.append(row)
    return rows

def completed_prefix(path,jobs):
    return len(read_completed(path,jobs))

class Policy:
    def __init__(self,path,device,*,bounded_ddim=False, audited_contract=None):
        self.device=torch.device(device)
        p=torch.load(path,map_location=self.device,weights_only=True)
        if p.get("smoke_only"):
            raise ValueError("Cannot evaluate a smoke checkpoint")
        if audited_contract is None and (p.get("train_episode_count"),p.get("validation_episode_count"))!=(41,9):
            raise ValueError("Formal evaluation requires the genuine 50-demo checkpoint")
        if audited_contract is not None and any(p.get(k)!=v for k,v in audited_contract.items()):
            raise ValueError("Checkpoint does not match the audited training cohort")
        if (p.get("geometry"),p.get("horizon"),p.get("chunk"))!=("upright_round",ACTION_HORIZON,EXECUTION_CHUNK):
            raise ValueError("Checkpoint geometry/horizon mismatch")
        self.model=DepthDiT().to(self.device).eval()
        self.model.load_state_dict(p["model"])
        self.stats={k:v.to(self.device) for k,v in p["normalizer"].items()}
        shapes={"state_mean":(17,),"state_std":(17,),"action_mean":(8,),"action_std":(8,)}
        if self.stats.keys()!=shapes.keys() or any(
            self.stats[k].shape!=shape or not torch.isfinite(self.stats[k]).all() or
            (k.endswith("_std") and not (self.stats[k]>0).all()) for k,shape in shapes.items()
        ):
            raise ValueError("Invalid normalization")
        self.alpha=cosine_schedule(self.device)
        self.steps=np.linspace(99,0,20,dtype=int).tolist()
        self.bounded_ddim=bounded_ddim
        if bounded_ddim:
            from depth_grasp_sampler import BOUNDED_DDIM, sampling_steps
            self.steps=sampling_steps(BOUNDED_DDIM)

    @torch.inference_mode()
    def predict(self,frame,rng):
        h,w=[depth_input(frame,0,k)[None].to(self.device) for k in ("head","wrist")]
        x=torch.from_numpy(state_input(frame,0))[None].to(self.device)
        x=(x-self.stats["state_mean"])/self.stats["state_std"]
        z=torch.randn((1,ACTION_HORIZON,8),device=self.device,generator=rng)
        for i,t in enumerate(self.steps):
            a=self.alpha[t]
            eps=self.model(z,torch.tensor([t],device=self.device),h,w,x)
            if self.bounded_ddim:
                from depth_grasp_sampler import BOUNDED_DDIM, ddim_update
                a_next=self.alpha[self.steps[i+1]] if i+1<len(self.steps) else None
                z=ddim_update(z,eps,a,a_next,BOUNDED_DDIM["normalized_clean_clip"])
            elif i==len(self.steps)-1:
                clean=(z-(1-a).sqrt()*eps)/a.sqrt()
                z=clean
            else:
                a_next=self.alpha[self.steps[i+1]]
                clean=(z-(1-a).sqrt()*eps)/a.sqrt()
                z=a_next.sqrt()*clean+(1-a_next).sqrt()*eps
        a=z[0]*self.stats["action_std"]+self.stats["action_mean"]
        if not torch.isfinite(a).all():
            raise ValueError("Nonfinite policy actions")
        return a.cpu().numpy()

def rollout(sim,env,policy,job,ref,scene,controls,*,guard_origin=None,after_stable_grasp=None):
    prepared=sim.prepare_exposed_slot(env,job,ref,scene)
    return rollout_prepared(sim,env,policy,(*prepared,job),controls,guard_origin=guard_origin,
                            after_stable_grasp=after_stable_grasp)


def rollout_prepared(sim,env,policy,actors,controls,*,guard_origin=None,after_stable_grasp=None,record_start=False,
                     record_plans=False,held_exit_extension=0,anchored_close_ticks=0):
    obs,actor,shelf,slot,body_target,arrival,job=actors
    if "base_hold" in controls:
        from depth_grasp_base_hold import BASE_HOLD, hold_arrival_pose
        if controls["base_hold"]!=BASE_HOLD:
            raise ValueError("Unknown base-hold protocol")
        arrival["base_hold_joint_target"]=hold_arrival_pose(env)
    rng=torch.Generator(device=policy.device).manual_seed(job["rollout_seed"])
    state=dict(reached_grasp=False,held_clear=False,ever_lost_after_grasp=False,error=None,steps=0)
    if record_plans:
        state["decoded_plans"]=[]
    if controls.get("diagnostic_hold_after_grasp"):
        state["gripper_hold_overrides"]=0
    n_hold=n_exit=0
    with sim.Capture(env,obs,actor,shelf,slot,retain_frames=False,body_target=body_target) as cap:
        if guard_origin is not None:
            cap.origin = guard_origin.copy()
        cap.register_rear(job)
        if cap.unwrapped.control_freq!=controls["control_hz"]:
            raise ValueError("Unexpected simulator control rate")
        velocity = getattr(policy, "joint_velocity", False)
        previous_measured = None
        if velocity:
            from depth_grasp_joint_velocity import CONTROL_HZ, step_feature
            if cap.unwrapped.control_freq != CONTROL_HZ:
                raise ValueError("Joint velocity requires the training control rate")
        body=cap.unwrapped.agent.robot
        indices={j.name:i for i,j in enumerate(body.get_active_joints())}
        bounds=sim.collect.as_numpy(body.qlimits)[0,[indices[n] for n in cap.joint_names]]
        prev=sim.collect.arm_state(cap.unwrapped,cap.joint_names)
        preclose_arm = prev[:7].copy()
        preclose_grip = float(np.clip((prev[7] - .02) / .03, -1., 1.))
        command_dynamics=None
        if "diagnostic_arm_command_dynamics" in controls:
            from depth_grasp_command_dynamics import ArmCommandDynamics
            command_dynamics=ArmCommandDynamics(prev[:7],bounds,controls["control_hz"],
                                                controls["diagnostic_arm_command_dynamics"])
        try:
            horizon = controls["max_steps"]
            for t in range(horizon + held_exit_extension):
                if t == horizon:
                    tail = cap.events[-12:]
                    continues_exit = (
                        state["reached_grasp"] and len(tail) == 12
                        and all(f["held"] and not f["target_neighbor_contact"] for f in tail)
                        and tail[-1]["clearance_m"] - tail[0]["clearance_m"] >= .001
                    )
                    if not continues_exit:
                        break
                    state["exit_extension_started_at"] = t + 1
                anchored_close = anchored_close_ticks and not state["reached_grasp"]
                if anchored_close and t >= anchored_close_ticks:
                    raise sim.Rejected("DiT did not produce a stable commanded closure at the preclose pose")
                state["steps"]=t+1
                if t%controls["chunk"]==0:
                    frame={k:np.asarray([v]) for k,v in cap.read(np.r_[prev,cap.body,0.,0.]).items()}
                    if velocity:
                        measured = frame["state"][0,:7].copy()
                        frame["joint_velocity"] = step_feature(measured, previous_measured)[None]
                    if t==0 and record_start:
                        state["initial_observation_sha256"]={
                            k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in frame.items()
                            if k not in {"action","stamp_s","phase"}}
                    if t==0 and not frame["head_mask"].any():
                        raise sim.Rejected("target missing from the head observation")
                    actions=policy.predict(frame,rng)
                    if record_plans:
                        # Do not rerun the sampler or consume its random stream.
                        state["decoded_plans"].append(dict(first_control_step=t+1,
                            observed_arm_gripper=frame["state"][0].tolist(), previous_command=prev.tolist(),
                            actions=np.asarray(actions).tolist()))
                elif velocity:
                    measured = sim.collect.arm_state(cap.unwrapped, cap.joint_names)[:7].copy()
                if velocity:
                    previous_measured = measured
                a=actions[t%controls["chunk"]]
                # Rate-limit predicted position targets before issuing simulator commands.
                if anchored_close:
                    q = preclose_arm
                elif command_dynamics is None:
                    q=np.clip(a[:7],bounds[:,0],bounds[:,1])
                    q=prev[:7]+np.clip(q-prev[:7],-.9/controls["control_hz"],.9/controls["control_hz"])
                else:
                    q=command_dynamics.step(a[:7])
                g=float(np.clip(a[7],-1,preclose_grip if anchored_close else 1.))
                if controls.get("diagnostic_hold_after_grasp") and state["reached_grasp"]:
                    # Oracle-assisted diagnostic only: the grasp event comes from the simulator.
                    state["gripper_hold_overrides"]+=int(g!=-1.)
                    g=-1.
                cap.tick(q,g)
                prev=np.r_[q,g]
                event=cap.events[-1]
                closure_verified = g < -.5 if anchored_close or controls.get("require_commanded_hold") else True
                n_hold=n_hold+1 if event["held"] and closure_verified else 0
                if n_hold>=controls["require_consecutive_holds"]:
                    state["reached_grasp"]=True
                    cap.phase=2
                    if after_stable_grasp is not None:
                        state["handoff_step"]=t+1
                        try:
                            after_stable_grasp(cap,controls)
                            state["held_clear"]=True
                        finally:
                            state["steps"]=max(len(cap.events),len(getattr(cap,"trace", ())))
                        break
                clear=(state["reached_grasp"] and event["held"] and event["clearance_m"]>=controls["clearance_m"]
                       and not event["target_neighbor_contact"])
                n_exit=n_exit+1 if clear else 0
                if n_exit>=controls["require_consecutive_holds"]:
                    state["held_clear"]=True
                    break
        except sim.Rejected as e:
            state["error"]=str(e)
            state["ever_lost_after_grasp"]=(state["reached_grasp"] and "lost physical grasp" in str(e))
        state.update(max_base_drift_m=cap.max_base_drift,max_lift_drift_m=cap.max_lift_drift,
                     forbidden_contacts=sorted(cap.contacts),**arrival,job_id=job["id"],actor=job["actor"],
                     sku=job["sku"],level=job["level"],column=job["column"],row=job["row"],
                     end_reason="held_clear" if state["held_clear"] else ("guard_rejected" if state["error"] else "timeout"))
    return state

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",type=Path,default=Path(SCENE_ROOT)/"manifest.json")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--resume",action="store_true",help="Resume an identical rollout manifest and checkpoint")
    p.add_argument("--preflight",action="store_true",help="Run three fixed cases in a separate smoke protocol")
    p.add_argument("--base-hold",action="store_true",help="Use the separate simulator position-hold protocol")
    args=p.parse_args()
    scene=json.loads(args.scene.read_text(encoding="utf-8"))
    manifest=build_manifest(scene,args.base_hold)
    if args.preflight:
        if args.checkpoint is None:
            p.error("--preflight requires --checkpoint")
        manifest=select_preflight(manifest)
    if args.resume and args.checkpoint is None:
        p.error("--resume requires --checkpoint")
    if args.checkpoint is None:
        args.output.mkdir(parents=True,exist_ok=False)
        save_json(args.output/"eval_manifest.json",manifest)
        return
    manifest["checkpoint_sha256"]=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    manifest["scene_manifest_sha256"]=hashlib.sha256(args.scene.read_bytes()).hexdigest()
    sources=(Path(__file__),Path(__file__).with_name("collect_depth_grasp_pilot.py"),
             Path(__file__).with_name("depth_grasp_contract.py"),Path(__file__).with_name("train_depth_grasp_dit.py"))
    if args.base_hold:
        sources+= (Path(__file__).with_name("depth_grasp_base_hold.py"),)
    manifest["source_sha256"]={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    import fcntl
    import os
    import subprocess
    import collect_depth_grasp_pilot as sim
    lock=(sim.ROOT/"data/after_contact_collection.lock").open("rb")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.device.startswith("cuda"):
        visible=os.environ.get("CUDA_VISIBLE_DEVICES","")
        if not visible.isdecimal():
            raise ValueError("Set CUDA_VISIBLE_DEVICES to exactly one physical GPU index")
        busy=subprocess.check_output(["nvidia-smi","-i",visible,"--query-compute-apps=pid",
                                      "--format=csv,noheader"],text=True)
        pids={int(line) for line in busy.splitlines() if line.strip().isdigit()}
        if pids-{os.getpid()}:
            raise RuntimeError(f"Evaluation GPU is already occupied: {sorted(pids)}")
    policy=Policy(args.checkpoint,args.device)
    results=args.output/"results.jsonl"
    if args.resume:
        previous=json.loads((args.output/"eval_manifest.json").read_text(encoding="utf-8"))
        if previous!=manifest:
            raise ValueError("Cannot resume with different scene, runner, checkpoint or protocol")
        start=completed_prefix(results,manifest["jobs"])
        if start==len(manifest["jobs"]):
            return
    else:
        args.output.mkdir(parents=True,exist_ok=False)
        save_json(args.output/"eval_manifest.json",manifest)
        start=0
    sim.initialize_sim()
    ref=sim.reconstruct_reference()
    config=dict(manifest["control"],control_hz=manifest["input"]["control_hz"])
    with sim.extended_lift():
        env=sim.get_env(args.scene.parent/"scene")
        try:
            with results.open("a" if args.resume else "x",encoding="utf-8",buffering=1) as f:
                for job in manifest["jobs"][start:]:
                    try:
                        row=rollout(sim,env,policy,job,ref,scene,config)
                    except sim.Rejected as error:
                        row=dict(job_id=job["id"],actor=job["actor"],sku=job["sku"],level=job["level"],
                                 column=job["column"],row=job["row"],reached_grasp=False,held_clear=False,
                                 steps=0,end_reason="fixture_setup_rejected",error=str(error))
                    f.write(json.dumps(row)+"\n")
                    f.flush()
                    os.fsync(f.fileno())
        finally:
            env.close()

if __name__=="__main__":
    main()
