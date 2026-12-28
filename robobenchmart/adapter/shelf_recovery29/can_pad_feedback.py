"""Physical opening commands for the isolated two-can simulation comparison."""
import numpy as np


def vertical_schedule(fk, start, bias, fraction, dt, recovery_steps=160):
    """Only remove the vertical component while seated. Restore the rest after clearance."""
    from scipy.spatial.transform import Rotation
    q, b, w = (np.asarray(x,float) for x in (start,bias,fraction))
    if (q.shape!=(7,) or b.shape!=(7,) or w.ndim!=1 or len(w)<2 or
            not np.isfinite(q).all() or not np.max(abs(b))<=.005 or
            w[0]!=1 or w[-1]!=0 or not np.all(np.diff(w)<=0) or
            not .001<=dt<=.1 or recovery_steps<48):
        raise ValueError("invalid seated vertical schedule")
    loaded = q+b
    home = fk(loaded)
    total = home[2,3]-fk(q)[2,3]
    if not .0001 <= total <= .005:
        raise ValueError("unverified vertical bias")
    height = min(total,.0015)
    def change(arm):
        out = fk(arm)
        return np.r_[out[:3,3]-home[:3,3],
                     Rotation.from_matrix(out[:3,:3]@home[:3,:3].T).as_rotvec()]
    jac = np.stack([change(loaded+d)/1e-5 for d in np.eye(7)*1e-5],axis=1)
    vertical = np.linalg.lstsq(jac,[0.,0.,height,0.,0.,0.],rcond=1e-5)[0]
    offsets = b-(1-w[:,None])*vertical
    path = np.array([change(loaded-t*vertical) for t in np.linspace(0.,1.,17)])
    lateral = np.max(np.linalg.norm(path[:,:2],axis=1))
    if not (lateral<=.000035 and np.max(abs(path[:,3:]))<=.0001 and
            abs(path[-1,2]+height)<=.000035):
        raise ValueError("vertical motion has excessive cross coupling")
    x = np.linspace(0.,1.,recovery_steps+1)[1:]
    restore = offsets[-1]*(1-x**3*(10-15*x+6*x*x))[:,None]
    route = np.vstack((offsets,restore))
    if not (np.max(abs(route))<=.005 and np.max(abs(np.diff(route,axis=0)))<=.002*dt
            and np.max(abs(np.diff(route,n=2,axis=0)))<=.25*dt**2):
        raise ValueError("vertical schedule exceeds rate or travel")
    return route, dict(height_m=float(height),remaining_m=float(total-height),peak_lateral_m=float(lateral),
                       peak_step_rad=float(np.max(abs(np.diff(route,axis=0)))))


def verify_mapping(names, arm_labels, indices, jaws):
    fingers = ["l_gripper_finger_joint","r_gripper_finger_joint"]
    if (len(names)!=len(set(names)) or len(arm_labels)!=7 or len(set(arm_labels))!=7
            or set(arm_labels).intersection(fingers)):
        raise ValueError("ambiguous robot joint list")
    if ([names.index(n) for n in arm_labels]!=list(indices) or
            [names.index(n) for n in fingers]!=list(jaws)):
        raise ValueError("planner and station disagree on joint order")


def encoder_rl(labels, values):
    sides = ("r_gripper_finger_joint", "l_gripper_finger_joint")
    if len(labels) != 2 or set(labels) != set(sides) or len(values) != 2:
        raise ValueError("ambiguous finger names")
    return np.array([values[list(labels).index(name)] for name in sides])


def midpoint_shift(initial_rl, current_rl):
    # Encoders are right, left. The positive axis points from right to left.
    jaws = np.asarray([initial_rl, current_rl], float)
    if jaws.shape != (2, 2) or not np.all((0 <= jaws) & (jaws <= .05)):
        raise ValueError("invalid jaw encoders")
    right, left = jaws[1]-jaws[0]
    return (right-left)/2


def pad_drift(reference, measured):
    """Signed whole-hand midpoint shift along the original right-to-left axis."""
    a,b=np.asarray([reference,measured],float)
    if a.shape!=(2,3) or not np.all(np.isfinite([a,b])):
        raise ValueError("invalid pad positions")
    axis=a[1]-a[0]
    span=np.linalg.norm(axis)
    if not .03<span<.15 or not .03<np.linalg.norm(b[1]-b[0])<.15:
        raise ValueError("invalid pad separation")
    return float((b-a).mean(axis=0)@(axis/span))


def shared_slew(base_delta, direction, previous, requested, dt):
    """Use only the joint slew left by the vertical path, never reverse feedback."""
    a,d=np.asarray(base_delta,float),np.asarray(direction,float)
    if (a.shape!=(7,) or d.shape!=(7,) or not np.isfinite([a,d]).all()
            or not .001<=dt<=.1 or not abs(previous)<=.0006 or not abs(requested)<=.0006
            or not abs(requested-previous)<=.0003*dt+1e-14):
        raise ValueError("invalid shared slew request")
    limit=.002*dt-1e-12
    if np.max(abs(a))>limit:
        raise ValueError("vertical path alone exceeds shared slew")
    step=requested-previous
    extra=d*step
    over=abs(a+extra)>limit
    if not np.any(over):
        return requested
    fraction=np.min((np.sign(extra[over])*limit-a[over])/extra[over])
    return float(previous+step*np.clip(fraction,0.,1.))


def correction(initial_rl, current_rl, previous, dt, restoring=False, *, projection=None, drift=None):
    if not (.001 <= dt <= .1 and abs(previous) <= .0006):
        raise ValueError("invalid feedback reference")
    desired = midpoint_shift(initial_rl, current_rl)
    if drift is not None:
        if projection is None or not np.isfinite(drift) or abs(drift)>.0001:
            raise ValueError("unverified pad midpoint drift")
        projection.update(encoder_only_m=float(desired),midpoint_error_m=float(drift))
        desired=previous-.5*drift
    if projection is not None:
        # A free wrist returns to neutral; the finger differential is no longer a setpoint.
        target = float(np.clip(desired, -.0006, .0006))
        projection.update(request_m=float(desired), projected_m=target,
                          saturated=bool(abs(desired)>.0006), restoring=bool(restoring))
        if not restoring and abs(desired-target) > .000080:
            raise ValueError("excess pad projection residual")
        desired = target
    elif abs(desired) > .0006:
        raise ValueError("outside pad correction envelope")
    if restoring:
        desired = 0.
    # 48 return commands at 20 Hz cover the entire 0.6 mm envelope.
    step = .0003*dt
    return float(np.clip(desired, previous-step, previous+step))
