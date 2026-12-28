"""Camera-only yaw estimate and gripper alignment for reverse flat-bottle trials."""
import numpy as np
from skill_path96 import fk, rz, solve, Rot
from reverse_wrist30 import reverse_upright


def edge_yaw(frames):
    # Use two disjoint spans on the body and cap, clear of the bottle behind it.
    light = np.asarray(frames[-3:])[:, 108:137, :, :3].mean(axis=3)
    y = 136 - np.argmax(light[:, ::-1] > 157, axis=1)
    spans = []
    for x in (slice(91,105), slice(160,171)):
        strip = y[:,x]
        if strip.min() < 115 or strip.max() > 132 or np.ptp(strip,axis=1).max() > 3:
            return None
        spans.append(np.mean(strip,axis=1))
    slope = spans[1] - spans[0]
    if np.ptp(slope) > 1.25 or not (0 <= slope.min() and slope.max() <= 12):
        return None
    # The neutral projection already slopes down by about 5.5 pixels.
    residual = float(np.median(slope)) - 5.5
    return 0. if abs(residual) < 1.25 else float(np.clip(-2.*residual,-8.,8.))


def aligned(steps, grip_y, yaw_deg):
    assert np.isfinite(yaw_deg) and abs(yaw_deg) <= 8
    steps = list(steps)
    prev = steps[3][1]
    residual = []
    for i in range(4,14):
        phase, joint, gap, duration, _ = steps[i]
        p = fk(joint)[:3,3].copy()
        p[2] += .006*np.interp(i,[5,6,9,11],[0.,1.,1.,0.])
        a = .17 + .10*np.interp(i,[3,5,11,13],[0.,1.,1.,0.])
        # Align before descent, then undo yaw only once clear of the shelf.
        yaw = np.deg2rad(yaw_deg)*np.interp(i,[3,5,11,13],[0.,1.,1.,0.])
        D = rz(yaw) @ Rot.from_euler('y',-a).as_matrix() @ np.array([[0,1,0],[1,0,0],[0,0,-1.]])
        q, dist, ang = solve(p,D,prev,.002,80)
        residual.append([dist*1000,np.degrees(ang)])
        steps[i] = (phase,q,gap,max(duration,.95*abs(q-prev).max()),dist)
        prev = q
    if not (np.max(residual,axis=0) < [.5,.5]).all():
        raise ValueError('yaw entry residual')
    out, turn = reverse_upright(steps, grip_y)
    return out, np.vstack([residual,turn])
