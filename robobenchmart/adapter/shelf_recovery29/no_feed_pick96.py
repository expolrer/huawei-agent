"""No-feed full shelf: calibrated single-row depth pick with an independent exit ledger."""
from pathlib import Path
import json, sys, signal
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import full_shelf_visual_probe as probe
from dataset_station import CAMERAS, as_array, dataset_reset
from probe_disturbance import StationHold
from shelf_base_repair import install
from pregrasp_check import load_planner
from original_pick_handoff import symbols, adopt_existing_station_lock
from recovery_acceptance import original_pick_score


def vision_frame(obs):
    frame = {}
    for label,name in CAMERAS.items():
        frame[label+"_depth_raw_mm"] = as_array(obs["sensor_data"][name]["depth"])[0,...,0].copy()
        for field in ("cam2world_gl","intrinsic_cv"):
            frame[label+"_"+field] = as_array(obs["sensor_param"][name][field])[0].copy()
    return frame


def pick(env, shelf, products, job, out):
    import cv2, mplib, sapien, collect_fixed_arm, collect_depth_grasp_pilot as sim
    import run_depth_grasp_front_stop_vision as vision
    from transforms3d.quaternions import mat2quat
    from mplib.collision_detection.fcl import CollisionRequest
    here = Path(__file__).parent
    sim.collect,sim.mplib,sim.sapien,sim.mat2quat = collect_fixed_arm,mplib,sapien,mat2quat
    limits = symbols(here/"collect_unified_transport.py", ("contact_depths","validate_contact_escape"),
                     dict(np=np,CONTACT_REQUEST=CollisionRequest(num_max_contacts=100,enable_contact=True)))
    sim.contact_depths,sim.validate_contact_escape = limits["contact_depths"],limits["validate_contact_escape"]
    sim.safe_reference_targets = symbols(here/"unified_transport_math.py",("safe_reference_targets",),dict(np=np))["safe_reference_targets"]
    station = symbols(here/"diagnose_depth_grasp_station_lock.py",("StationLock","yaw_motion"),
                      dict(JOINTS=tuple(probe.STATION),HALF_WIDTH=1e-6,MAX_LOCK_ERROR=.00025))["StationLock"](sim)
    b = env.unwrapped
    adopt_existing_station_lock(station,b)
    target = products[job["actor"]]
    lo,hi = map(np.asarray,(job["collision_min_m"],job["collision_max_m"]))
    # PickVision expects the slot datum, not the centre of the first item.
    depth = float((lo[1]+hi[1])/2)
    datum = depth - float(np.mean((hi-lo)[:2]))/2 - .003
    dock = SimpleNamespace(frame=probe.matrix(shelf), x=float((lo[0]+hi[0])/2),
                           stop_y=datum,dock_z=float(lo[2]))
    trace = []
    movie = cv2.VideoWriter(str(out/"head_wrist.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),float(b.control_freq),(960,360))
    if not movie.isOpened():
        raise RuntimeError("video writer unavailable")
    def record(obs):
        movie.write(np.hstack([cv2.resize(as_array(obs["sensor_data"][name]["rgb"])[0],(480,360))
                               for name in CAMERAS.values()])[:,:,::-1].copy())
    class Capture(sim.Capture):
        def read(self,commands):
            return vision_frame(self.obs)
        def monitor(self):
            super().monitor()
            station.measure(b)
            for link in (b.agent.finger1_link,b.agent.finger2_link):
                f = as_array(b.scene.get_pairwise_contact_forces(link,target))
                if not np.linalg.norm(f)<=50:
                    raise sim.Rejected("50N finger limit")
            if self.contacts or self.target_neighbor_contact:
                raise sim.Rejected("contact guard "+str(self.contacts))
        def tick(self,q,g):
            super().tick(q,g)
            trace.append(dict(event=self.events[-1],phase=self.phase,arm=np.asarray(q).tolist(),grip=float(g)))
            record(self.obs)
    from types import ModuleType
    bridge = ModuleType("diagnose_depth_grasp_arrival")
    bridge.planner_for = lambda e:load_planner(e,planner)
    try:
        obs = b.get_obs()
        record(obs)
        body = as_array(b.agent.controller.controllers["body"].qpos)[0].copy()
        args = (obs,target,shelf,vision.calibrated_stop(dock),body,None,job)
        signal.signal(signal.SIGALRM,sim.planning_timeout)
        with patch.dict(sys.modules,{"diagnose_depth_grasp_arrival":bridge}),patch.object(sim,"Capture",Capture):
            signal.alarm(180)
            result = vision.visual_pick(sim,env,args,sim.collect.fixed_body_state(b),dock)
        return dict(result=result,score=original_pick_score(trace,result),ticks=len(trace),
                    station_max=station.max_error.tolist(),depth_center_m=depth,datum_m=datum)
    finally:
        signal.alarm(0)
        movie.release()
        (out/"trace.json").write_text(json.dumps(trace,default=lambda x:x.tolist()))


def trial(env,shelf,products,record,key,profile,front,impulse,out,*args,**kwargs):
    out.mkdir()
    dataset_reset(env,profile)
    hold = StationHold(env)
    for i in range(100):
        hold.step()
    rows = sorted([v for v in manifest["placement_records"] if v["level"]==record["level"]
                   and v["column"]==record["column"]],key=lambda x:x["row"])
    if [v["row"] for v in rows]!=[1,2,3] or rows[0]["actor"]!=record["actor"]:
        raise ValueError("column mismatch")
    result = dict(case=key,rows=[x["actor"] for x in rows],row2="not_entered")
    result["front"] = pick(env,shelf,products,record,out)
    if result["front"]["score"]["held_clear"]:
        import sapien
        actor = products[record["actor"]]
        future = [products[v["actor"]] for v in rows[1:]]
        before = np.stack([probe.matrix(item) for item in future])
        # Same retirement protocol as evaluate_depth_grasp_sequence: only outside the shelf.
        actor.set_pose(sapien.Pose(p=[19.,18.,1.],q=actor.pose.sp.q))
        result["retired_after_verified_exit"] = True
        result["row2"]="opening_outside"
        row_out = out/"second"
        row_out.mkdir()
        def save():
            (out/"sequence.json").write_text(json.dumps(result,default=lambda x:x.tolist(),indent=2))
        save()
        pose = hold.joints_now()[4:11].copy()
        peak = 0.
        for g in np.r_[np.linspace(-1.,.6,33),np.full(12,.6)]:
            hold.step(pose,float(g))
            now = np.stack([probe.matrix(item) for item in future])
            peak = max(peak,float(np.linalg.norm(now[:,:3,3]-before[:,:3,3],axis=1).max()))
            if peak>.0015:
                result.update(row2="rear_motion_guard",transition_peak_m=peak)
                save()
                return result
        second = dict(rows[1])
        for side in ("collision_min_m","collision_max_m"):
            second[side] = list(second[side])
            second[side][2] -= manifest["simulation_spawn_lift_m"]
        result.update(row2="fresh_observation",transition_peak_m=peak)
        save()
        result["second"] = pick(env,shelf,products,second,row_out)
        result["row2"] = "exit_verified" if result["second"]["score"]["held_clear"] else "not_verified"
        save()
    return result


if __name__=="__main__":
    root,stations,planner,out = map(Path,sys.argv[1:5])
    case=sys.argv[5]
    published=root/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    manifest=json.loads((published/"manifest.json").read_bytes())
    probe.PREVIEWS.add(case)
    with patch.object(probe,"trial",trial),install("recovery",out):
        probe.run(root/"shelf_recovery_assets_v01",root/"recovery_v01/shelf_calibration.json",
                  out,"cuda:0",case,False,"nudge",published_shelf=published,
                  aligned_stations=(stations,"f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878"))
