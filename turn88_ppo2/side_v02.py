"""Candidate reset only for offline verification; quaternion order xyzw."""
import numpy as np
from scipy.spatial.transform import Rotation

# Centre X, lane offset, yaw, height above hull support, local up in object axes.
STARTS={
    0:(.463,0.,.02,.031977279,[-.923870125,-.382674010,.004959300]),
    14:(.467,0.,0.,.031414255,[.169269391,-.985545248,-.006959700]),
    33:(.449,.035,.28,.050996620,[.997810228,.066032202,-.003807600]),
    34:(.451,-.015,-.38,.050882185,[-.995201874,.075640198,-.062062798]),
    35:(.469,-.020,0.,.070358897,[.999957324,-.005676400,-.007288900]),
}


def placement(item,k,seed):
    x,y,yaw,height,up=STARTS[k]
    rng=np.random.default_rng(seed)
    yaw+=rng.uniform(-.015,.015)
    x+=rng.uniform(-.001,.001)
    y+=rng.uniform(-.005,.005)
    z=np.array(up)/np.linalg.norm(up)
    u=np.cross([0,0,1],z)
    u/=np.linalg.norm(u)
    R=Rotation.from_euler('z',yaw)*Rotation.from_matrix(np.array([u,np.cross(z,u),z]))
    center=np.array([x,item['xyz'][1]+y,.18+.4*item['level']+height+.002])
    return np.r_[center-R.apply(np.mean(item['bounds'],axis=0)),R.as_quat()]
