"""Pure helpers for a shared, fixed-duration Cartesian transport skill."""
import numpy as np


def safe_reference_targets(path,start,hz,max_velocity,max_acceleration):
    path=np.asarray(path,dtype=float);start=np.asarray(start,dtype=float)
    if path.ndim!=2 or path.shape[1]!=7 or not len(path) or start.shape!=(7,) or not np.isfinite(path).all():
        raise ValueError('Invalid reference path')
    def envelope(targets):
        velocity=np.diff(np.vstack([start,targets]),axis=0)*hz
        acceleration=np.diff(np.vstack([np.zeros((1,7)),velocity]),axis=0)*hz
        return dict(max_velocity=float(np.abs(velocity).max()),max_acceleration=float(np.abs(acceleration).max()))
    original=envelope(path)
    if original['max_velocity']<=max_velocity+1e-5 and original['max_acceleration']<=max_acceleration+1e-5:
        return path.astype(np.float32),False,original,original
    points=np.vstack([start,path]);index=np.arange(len(points),dtype=float)
    # Keep the original time profile and only stretch it; do not introduce a new ease curve.
    for steps in range(len(path)+1,2*len(path)+1):
        sample=np.linspace(0,len(path),steps+1)[1:]
        targets=np.stack([np.interp(sample,index,points[:,j]) for j in range(7)],axis=1).astype(np.float32)
        executed=envelope(targets)
        if executed['max_velocity']<=max_velocity+1e-5 and executed['max_acceleration']<=max_acceleration+1e-5:
            return targets,True,original,executed
    raise ValueError('Reference path cannot satisfy dynamics within bounded two-fold stretch')


def select_reference_exit(poses,goal_position,goal_quaternion,max_error=.008):
    poses=np.asarray(poses,dtype=float)
    if poses.ndim!=2 or poses.shape[1]!=7 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError('Invalid reference exit poses')
    goal_quaternion=np.asarray(goal_quaternion,dtype=float)
    normalized=poses[:,3:]/np.linalg.norm(poses[:,3:],axis=1,keepdims=True)
    similarity=np.abs(normalized@(goal_quaternion/np.linalg.norm(goal_quaternion)))
    errors=np.linalg.norm(poses[:,:3]-np.asarray(goal_position),axis=1)
    valid=(similarity>=.999)&(errors<=max_error)
    if not valid.any():raise ValueError('No geometry-verified shelf exit before original release')
    indices=np.flatnonzero(valid);index=int(indices[np.argmin(errors[indices])])
    return index,float(errors[index])


DEFAULT_CONFIG=dict(retreat_m=.18,lift_m=.07,carry_above_basket_m=.4,
    release_above_basket_m=.4,retreat_steps=144,carry_steps=192,descend_steps=128,
    open_steps=12,settle_steps=60,max_joint_velocity=.9,max_joint_acceleration=2.5,
    stable_steps=20,stable_motion_m=.01,max_body_drift=.03,max_base_translation=.02)


def retime(path,start,steps,hz=20,max_velocity=.9,max_acceleration=2.5):
    path=np.asarray(path,dtype=np.float64);start=np.asarray(start,dtype=np.float64)
    if path.ndim!=2 or path.shape[1]!=7 or start.shape!=(7,) or steps<3 or not np.isfinite(path).all():
        raise ValueError('Invalid seven-joint path')
    points=np.vstack([start,path]);distance=np.arange(len(points),dtype=float)
    if np.max(np.abs(points-start))<1e-10:return np.repeat(start[None],steps,axis=0).astype(np.float32)
    t=np.linspace(0,1,steps+1)[1:];smooth=10*t**3-15*t**4+6*t**5
    targets=np.stack([np.interp(smooth*distance[-1],distance,points[:,j]) for j in range(7)],axis=1)
    velocity=np.diff(np.vstack([start,targets]),axis=0)*hz
    acceleration=np.diff(np.vstack([np.zeros((1,7)),velocity]),axis=0)*hz
    if np.abs(velocity).max()>max_velocity+1e-5:raise ValueError(f'Shared phase velocity {np.abs(velocity).max():.4f} exceeds {max_velocity}; steps={steps}, source_nodes={len(path)}')
    if np.abs(acceleration).max()>max_acceleration+1e-5:raise ValueError(f'Shared phase acceleration {np.abs(acceleration).max():.4f} exceeds {max_acceleration}; steps={steps}, source_nodes={len(path)}')
    return targets.astype(np.float32)


def release_stability(positions,held,goal,tolerance=.25,window=20,motion_limit=.01):
    positions=np.asarray(positions,dtype=float);held=np.asarray(held,dtype=bool)
    if len(positions)<window:return dict(passed=False,reason='insufficient_post_release_frames')
    tail=positions[-window:];in_goal=np.all(np.abs(tail-np.asarray(goal))<=tolerance,axis=1)
    motion=float(np.linalg.norm(tail-tail[-1],axis=1).max())
    return dict(passed=bool(in_goal.all() and not held[-window:].any() and motion<=motion_limit),
                stable_window_steps=window,all_target_centers_in_goal=bool(in_goal.all()),
                released_entire_window=bool(not held[-window:].any()),max_motion_m=motion)
