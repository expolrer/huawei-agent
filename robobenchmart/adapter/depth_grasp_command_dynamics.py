"""Rate- and acceleration-bounded arm commands that can brake before a joint limit."""

import numpy as np
from pathlib import Path

from depth_grasp_target_anchor import load


ARM_DYNAMICS = dict(protocol="sampled_arm_velocity_acceleration_tracking_v2", max_vel_rad_s=.9,
                    max_acc_rad_s2=2.5, filter_gripper=False)


def paired_motion(original, changed, source, candidate, hz):
    if original["reset_after_start"] or changed["reset_after_start"]:
        raise ValueError("Arm dynamics comparison must not reset between rows")
    info=dict(same_first_start=False,setup_rejected_on_both=not original["rows"] and not changed["rows"],
              arm_dynamics_bound_verified_rows=0,first_command_rad=None,first_motion_peak_accel_rad_s2=None)
    for pick in changed["rows"]:
        if Path(pick["trace"]).name!=pick["trace"] or not pick["initial_fingerprint"]:
            raise ValueError("No verified starting evidence for the bounded arm command trace")
        trace=load(candidate/pick["trace"])
        frames=trace["steps"]
        if trace["preparation"] or trace["between_pick_transition"]:
            raise ValueError("Command dynamics evaluation changed the original between-row protocol")
        if not frames:
            continue
        axes=np.asarray([pick["initial_fingerprint"]["arm"][:7]]+[s["command_arm"] for s in frames])
        speeds=np.diff(axes,axis=0)*hz
        acc=np.diff(np.vstack([np.zeros((1,7)),speeds]),axis=0)*hz
        if not np.isfinite(acc).all() or np.abs(speeds).max()>.90002 or np.abs(acc).max()>2.5005:
            raise ValueError("Recorded executed command did not obey the bounded arm protocol")
        info["arm_dynamics_bound_verified_rows"]+=1
    if not original["rows"] or not changed["rows"]:
        return info
    a,b=original["rows"][0],changed["rows"][0]
    if (a["actor"],a["row"])!=(b["actor"],b["row"]) or b["row"]!=1 or Path(a["trace"]).name!=a["trace"]:
        raise ValueError("Arm dynamics comparison changed the target identity")
    start=a["initial_fingerprint"]
    if start is None or start!=b["initial_fingerprint"]:
        return info
    info["same_first_start"]=True
    t0,t1=(load(d/p["trace"])["steps"] for d,p in ((source,a),(candidate,b)))
    if t0 and t1:
        info["first_command_rad"]=[float(np.max(np.abs(np.asarray(t[0]["command_arm"])-start["arm"][:7]))) for t in (t0,t1)]
        short=min(12,len(t0),len(t1))
        info["common_first_peak_steps"]=short
        info["first_motion_peak_accel_rad_s2"]=[max(s["max_command_acceleration"] for s in t[:short]) for t in (t0,t1)]
    return info


def braking_speed(distance, dv, dt, velocity_limit):
    """Largest first velocity whose immediate brake-to-zero fits in distance."""
    lo=np.zeros_like(distance,dtype=float)
    hi=np.full_like(lo,velocity_limit)
    for _ in range(42):
        mid=(lo+hi)*.5
        ticks=np.ceil(mid/dv)
        required=dt*(ticks*mid-dv*ticks*(ticks-1)*.5)
        fits=required<=distance
        lo=np.where(fits,mid,lo)
        hi=np.where(fits,hi,mid)
    return lo


class ArmCommandDynamics:
    def __init__(self, start, joint_bounds, hz, config):
        self.q=np.asarray(start,dtype=float).copy()
        self.bounds=np.asarray(joint_bounds,dtype=float).copy()
        if (config!=ARM_DYNAMICS or self.q.shape!=(7,) or self.bounds.shape!=(7,2)
                or not np.isfinite(hz) or hz<=0
                or not np.isfinite(self.q).all() or not np.isfinite(self.bounds).all()
                or np.any(self.q<self.bounds[:,0]) or np.any(self.q>self.bounds[:,1])):
            raise ValueError("Arm dynamics needs a valid initial command and joint limits")
        self.dt=1./hz
        self.dv=config["max_acc_rad_s2"]*self.dt
        self.speed=config["max_vel_rad_s"]
        self.v=np.zeros_like(self.q)

    def step(self, target):
        proposed=np.asarray(target,dtype=float)
        if proposed.shape!=(7,) or not np.isfinite(proposed).all():
            raise ValueError("Invalid predicted arm target")
        desired=np.clip(proposed,self.bounds[:,0],self.bounds[:,1])-self.q
        # Track the next position sample, not a stationary final goal. Brake
        # near physical bounds only; do not slow an already feasible path.
        v_target=desired/self.dt
        lower=np.maximum(self.v-self.dv,-braking_speed(self.q-self.bounds[:,0],self.dv,self.dt,self.speed))
        upper=np.minimum(self.v+self.dv,braking_speed(self.bounds[:,1]-self.q,self.dv,self.dt,self.speed))
        if np.any(lower-upper>1e-9):
            raise ValueError("No dynamically feasible arm command before the joint limit")
        v=np.maximum(lower,np.minimum(v_target,upper))
        q=self.q+self.dt*v
        if (np.any(q<self.bounds[:,0]-1e-10) or np.any(q>self.bounds[:,1]+1e-10)
                or np.any(np.abs(v)>self.speed+1e-9) or np.any(np.abs(v-self.v)>self.dv+1e-9)):
            raise ValueError("Projected arm command crossed a dynamics bound")
        self.v=v
        self.q=q
        return q.copy()
