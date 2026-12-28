"""Frozen arm-chain FK and limit-bounded endpoint IK; no collision or control."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def pose(xyz,matrix):
    t=np.eye(4)
    t[:3,:3]=matrix
    t[:3,3]=xyz
    return t


def vector(fields,key,default):
    data=np.fromstring(fields.get(key,default),sep=" ")
    if data.shape!=(3,) or not np.isfinite(data).all():
        raise ValueError("Invalid frozen chain geometry")
    return data


def target_pose(position,forward,closing):
    if (not np.isclose(np.linalg.norm(forward),1.) or not np.isclose(np.linalg.norm(closing),1.)
            or abs(np.dot(forward,closing))>1e-5):
        raise ValueError("Invalid Fetch tool axes")
    return pose(position,np.column_stack([np.cross(closing,forward),closing,forward]))


class ArmChain:
    def __init__(self,chain):
        if (len(chain)!=8 or [r["kind"] for r in chain]!=["revolute"]*7+["fixed"]
                or chain[0]["parent"]!="torso_lift_link" or chain[-1]["child"]!="gripper_link"
                or any(a["child"]!=b["parent"] for a,b in zip(chain,chain[1:]))):
            raise ValueError("Expected the frozen seven-joint torso-to-TCP chain")
        self.names=tuple(j["name"] for j in chain[:-1])
        self.bounds=np.array([[float(j["limits"][k]) for k in ("lower","upper")] for j in chain[:-1]])
        if not np.isfinite(self.bounds).all() or np.any(self.bounds[:,0]>=self.bounds[:,1]):
            raise ValueError("Missing actual physical bounds")
        self.links=[pose(vector(j["origin"],"xyz","0 0 0"),
                         Rotation.from_euler("xyz",vector(j["origin"],"rpy","0 0 0")).as_matrix())
                    for j in chain]
        self.axes=np.stack([vector(j["axis"],"xyz","1 0 0") for j in chain[:-1]])
        if not np.allclose(np.linalg.norm(self.axes,axis=1),1.,atol=1e-7,rtol=0):
            raise ValueError("Invalid joint axes")

    def fk(self,q):
        t=np.eye(4)
        matrices=Rotation.from_rotvec(self.axes*np.asarray(q)[:,None]).as_matrix()
        for link,m in zip(self.links,matrices):
            t=t@link
            t[:3,:3]=t[:3,:3]@m
        return t@self.links[-1]

    def solve(self,target,q,*,allow_neutral=True):
        def residual(x):
            got=self.fk(x)
            r=Rotation.from_matrix(target[:3,:3].T@got[:3,:3]).as_rotvec()
            return np.r_[got[:3,3]-target[:3,3],.2*r]
        low,high=self.bounds.T
        initial=np.clip(q,low+1e-8,high-1e-8)
        seeds=(initial,(low+high)*.5) if allow_neutral else (initial,)
        best=None
        for seed in seeds:
            res=least_squares(residual,seed,bounds=(low,high),max_nfev=80,
                              gtol=1e-8,ftol=1e-8,xtol=1e-8)
            distance=float(np.linalg.norm(res.fun[:3]))
            angle=float(np.rad2deg(np.linalg.norm(res.fun[3:])/.2))
            ok=distance<=.002 and angle<=1
            m=dict(solved=ok,position_error_mm=1000*distance,angle_error_deg=angle,q=res.x.tolist())
            quality=(float(np.linalg.norm(res.fun)),m)
            if best is None or quality[0]<best[0]:
                best=quality
            if ok:
                return m
        return best[1]
