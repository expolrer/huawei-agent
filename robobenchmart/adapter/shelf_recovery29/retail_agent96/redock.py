"""Leave a station, shift in the aisle, then drive back in. No pose writes."""
import numpy as np
from drive_head import dock_matrix,heading,wrap,matrix,STATION

def redock(d,station):
    goal=dock_matrix(station)
    d.cmd[:7]=d.hold.joints_now()[4:11]
    d.cmd[10]=d.hold.joints_now()[3]
    d.lock(STATION[3:],True)
    d.lock(STATION[:3],False)
    def pose():return matrix(d.hold.base)
    def stop():
        for _ in range(18):d.tick()
    def turn(angle):
        for _ in range(290):
            e=wrap(angle-heading(pose()))
            if abs(e)<.00005:break
            d.tick(0,np.clip(1.7*e,-.45,.45))
        stop()
        if abs(wrap(angle-heading(pose())))>.0005:raise RuntimeError('turn settling')
    def translate(direction,point):
        axis=np.array([np.cos(direction),np.sin(direction)])
        for _ in range(270):
            t=pose()
            e=(point-t[:2,3])@axis
            if abs(e)<.00008:break
            d.tick(np.clip(1.6*e,-.12,.12),np.clip(2.5*wrap(direction-heading(t)),-.05,.05))
        stop()
    d.phase='back_out'
    theta=heading(goal)
    translate(theta,pose()[:2,3]-.50*goal[:2,0])
    d.phase='aisle'
    lateral=goal[:2,1]@(goal[:2,3]-pose()[:2,3])
    if abs(lateral)>.002:
        side=theta+np.sign(lateral)*np.pi/2
        turn(side)
        translate(side,goal[:2,3])
        turn(theta)
    d.lock(STATION[:3],True)
    # Change to the next calibrated standby posture while clear of the shelf.
    d.phase='standby'
    q0=d.cmd[:8].copy()
    q1=np.r_[station['arm_rad'],(station['measured_jaw_m']-.02)/.03]
    for t in np.arange(1,101)/100:
        d.cmd[:8]=q0+(q1-q0)*t**3*(10-15*t+6*t*t)
        d.tick()
    d.lift(station['lift_m']-.06)
    d.approach(station)
    d.save()
