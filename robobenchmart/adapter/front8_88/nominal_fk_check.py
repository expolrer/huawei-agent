"""Offline validation only: no simulator, motion commands or saved trajectories."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from lift_path import generate, kinematics
from dev_station import plan, ids, sha

def ramp(u):
    u=np.clip(u,0,1)
    return u**3*(10-15*u+6*u*u)

def check(root):
    rows=plan()
    fk,arm=kinematics(root)
    ref=root/'episode-000-agl3qvy9/ep_000.npz'
    assert sha(ref)=='62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070'
    src=generate(root,np.load(ref)['action'][:266])
    np.testing.assert_array_equal(src,np.load(root/'liftD/00/movie.npz')['action'])
    old=json.loads((root/'liftD/00/start.json').read_bytes())
    mount=np.array(old['mount'])
    p,r=fk(np.array(old['start_q']))
    tool=np.linalg.inv(mount)@old['links']['gripper_link']
    origin=ET.parse(root/'fetch_basket_lift800.urdf').find(".//joint[@name='gripper_axis']/origin")
    fixed=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy'),sep=' ')).as_matrix()
    np.testing.assert_allclose(np.c_[r@fixed,p],tool[:3],atol=1e-5)
    nominal=np.eye(4)
    nominal[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
    nominal[:3,3]=-nominal[:3,:3]@np.array([1.,0.,.15235192714012052])
    shift=np.linalg.inv(nominal)@mount
    turn=Rotation.from_matrix(shift[:3,:3]).as_rotvec()
    dst=src.copy()
    for i in range(87,259):
        q=src[i,:7].astype(float)
        p,r=fk(q)
        w=ramp((i-86)/84)*ramp((259-i)/37)
        point=p+w*(shift[:3,:3]@p+shift[:3,3]-p)
        target=Rotation.from_rotvec(w*turn).as_matrix()@r
        def error(x):
            pos,rot=fk(x)
            return np.r_[pos-point,.2*Rotation.from_matrix(rot@target.T).as_rotvec(),.0001*(x-q)]
        dst[i,:7]=least_squares(error,q,gtol=1e-12,max_nfev=40).x
        assert abs(error(dst[i,:7])[:6]).max()<1e-5
    np.testing.assert_array_equal(dst[:87],src[:87])
    np.testing.assert_array_equal(dst[259:],src[259:])
    np.testing.assert_array_equal(dst[:,7],src[:,7])
    for j,joint in enumerate(arm):
        if joint.get('type')!='continuous':
            limit=joint.find('limit')
            assert float(limit.get('lower'))<=dst[:,j].min()<=dst[:,j].max()<=float(limit.get('upper'))
    v=np.diff(dst[:,:7],axis=0)*20
    print('max velocity / acceleration',abs(v).max(),abs(np.diff(v,axis=0)).max()*20)
    assert abs(v).max()<=.9 and abs(np.diff(v,axis=0)).max()*20<=2.5
    for i in ids:
        case=json.loads((root/f'front400_v2/dev_station02/{i:03}/result.json').read_bytes())
        assert case['actor']==rows[i]['actor'] and case['seed']==int(rows[i]['seed'])
        actual=np.array(case['mount'])
        def deviation(a):
            return max(np.linalg.norm((actual@np.r_[fk(q[:7])[0],1]-mount@np.r_[fk(s[:7])[0],1])[:3])*1000
                       for q,s in zip(a[170:223],src[170:223]))
        print(i,'peak mm 170:223',deviation(src),deviation(dst))
    return dst

if __name__=='__main__':
    check(Path(__file__).resolve().parent.parent)
