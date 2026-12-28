"""Orient the wrist outside the base before descending into the basket."""
from upright_motion import tool,bounds,least_squares,Rotation
import numpy as np

def interpolate(q,lift,offset,goal,n=80,*,yaw=1.91):
    tcp,r,_,_=tool(q,lift)
    start=tcp+r@offset
    delta=Rotation.from_matrix(Rotation.from_euler('z',yaw).as_matrix()@r.T).as_rotvec()
    points=[]
    for t in np.arange(1,n+1)/n:
        xyz=(1-t)*start+t*goal
        orient=Rotation.from_rotvec(t*delta).as_matrix()@r
        def residual(j):
            p,rot,_,_=tool(j,lift)
            return np.r_[p+rot@offset-xyz,.15*(rot-orient).flatten(),.003*(j-q)]
        fit=least_squares(residual,q,bounds=bounds,max_nfev=35)
        if np.linalg.norm(fit.fun[:-7])>.0015 or max(abs(fit.x-q))>.15:
            raise ValueError('wrist orientation path')
        q=fit.x
        points.append(q)
    # During vertical descent XY is constant. Test all forearm centerline samples.
    c=tool(q,lift)[3]
    if np.linalg.norm(np.linspace(c[3,:2],c[5,:2],31),axis=1).min()<.35:
        raise ValueError('forearm too close to base')
    return np.array(points)
