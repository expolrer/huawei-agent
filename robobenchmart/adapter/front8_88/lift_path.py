import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
import xml.etree.ElementTree as ET

def kinematics(root):
    joints={j.get('name'):j for j in ET.parse(root/'fetch_basket_lift800.urdf').findall('joint')}
    names='shoulder_pan shoulder_lift upperarm_roll elbow_flex forearm_roll wrist_flex wrist_roll'.split()
    def vec(node):return np.fromstring(node.get('xyz'),sep=' ')
    arm=[joints[name+'_joint'] for name in names]
    xyz=np.stack([vec(j.find('origin')) for j in arm])
    axes=np.stack([vec(j.find('axis')) for j in arm])
    tool=vec(joints['gripper_axis'].find('origin'))
    assert all(j.find('origin').get('rpy')=='0 0 0' for j in arm)
    def fk(q):
        R=np.eye(3);p=np.zeros(3)
        for t,a in zip(xyz,Rotation.from_rotvec(axes*q[:,None]).as_matrix()):
            p+=R@t
            R=R@a
        return p+R@tool,R
    return fk,arm

def generate(root,source):
    fk,_=kinematics(root)
    actions=source.copy()
    q=actions[208,:7].astype(float)
    start,r0=fk(q)
    last=actions[259,:7].astype(float)
    end,r1=fk(last)
    delta=Rotation.from_matrix(r1@r0.T).as_rotvec()
    for j in range(50):
        u=np.clip((j+1-12)/38,0,1)
        s=u*u*(3-2*u)
        v=min((j+1)/12,1)
        point=start+s*(end-start)
        point[2]=start[2]+.020*v*v*(3-2*v)+s*(end[2]-start[2]-.020)
        target=Rotation.from_rotvec(delta*s).as_matrix()@r0
        hint=actions[208,:7]*(1-s)+last*s
        def err(x):
            p,r=fk(x)
            return np.r_[p-point,.2*Rotation.from_matrix(r@target.T).as_rotvec(),.0001*(x-hint)]
        q=least_squares(err,q,gtol=1e-12,max_nfev=35).x
        assert abs(err(q)[:6]).max()<1e-5
        actions[209+j,:7]=q
    assert np.array_equal(actions[:209],source[:209]) and np.array_equal(actions[259:],source[259:])
    assert np.array_equal(actions[:,7],source[:,7])
    vel=np.diff(actions[207:,:7],axis=0)*20
    print('lift path',start,end,'max speed/accel',abs(vel).max(),abs(np.diff(vel,axis=0)).max()*20,flush=True)
    return actions
