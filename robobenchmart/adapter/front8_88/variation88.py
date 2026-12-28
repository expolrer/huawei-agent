import numpy as np
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET

def shifted(root,actions,delta):
    # Translate grasp in torso coordinates; blend to zero at both shared postures.
    joints={j.get('name'):j for j in ET.parse(root/'fetch_basket_lift800.urdf').findall('joint')}
    chain=[joints[n+'_joint'] for n in 'shoulder_pan shoulder_lift upperarm_roll elbow_flex forearm_roll wrist_flex wrist_roll'.split()]
    def xyz(j):return np.fromstring(j.get('xyz'),sep=' ')
    links=[xyz(j.find('origin')) for j in chain]
    axes=np.stack([xyz(j.find('axis')) for j in chain])
    tool=xyz(joints['gripper_axis'].find('origin'))
    def fk(q):
        p=np.zeros(3);R=np.eye(3);points=[];dirs=[]
        for a,t,r in zip(axes,links,Rotation.from_rotvec(axes*q[:,None]).as_matrix()):
            p=p+R@t
            points.append(p);dirs.append(R@a)
            R=R@r
        p=p+R@tool
        return p,R,np.c_[np.cross(dirs,p-points),dirs].T
    out=actions.copy()
    for i in range(87,258):
        t=min((i-86)/75,(258-i)/35,1)
        q=actions[i,:7].astype(float)
        p,R,_=fk(q)
        goal=p+delta*t*t*(3-2*t)
        for _ in range(4):
            x,U,J=fk(q)
            err=np.r_[goal-x,Rotation.from_matrix(R@U.T).as_rotvec()]
            q+=np.linalg.lstsq(J,err,rcond=1e-7)[0]
        assert abs(err).max()<1e-6
        out[i,:7]=q
    assert np.isfinite(out).all() and np.array_equal(actions[:,7],out[:,7])
    assert abs(np.diff(out[:,:7],axis=0)).max()*20<=.90001
    assert abs(np.diff(out[:,:7],n=2,axis=0)).max()*400<=2.50001
    return out
