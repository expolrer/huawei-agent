"""Offline only: compare rigid carry versus measured target motion after attachment."""
import json
import numpy as np
from scipy.spatial.transform import Rotation


def movement(poses, geometry, start):
    if not (poses.shape[1:] == (3,4,4) and 0 < start < len(poses)
            and np.isfinite(poses).all()):
        raise ValueError('incomplete pose trace')
    inward=geometry['shelf'][:3,1]
    def support(actor,key):
        local=(geometry[key]-poses[0,actor,:3,3])@poses[0,actor,:3,:3]
        return local
    front=support(1,'front')
    rear=support(2,'rear')
    relative=np.linalg.solve(poses[start,0],poses[start,1])
    rows=[]
    for palm,bottle,back in poses[start:start+9]:
        rigid=palm@relative
        actual=np.linalg.solve(palm,bottle)
        dr=Rotation.from_matrix(actual[:3,:3]@relative[:3,:3].T)
        def extent(p):
            return (front@(p[:3,:3].T@inward)).max()+p[:3,3]@inward
        edge=(rear@(back[:3,:3].T@inward)).min()+back[:3,3]@inward
        if not rows:
            initial_edge=edge
            initial_extent=extent(bottle)
        # Positive terms open the gap. Separate translation from rotation about the actor origin.
        palm_term=1000*(initial_extent-extent(rigid))
        translation=1000*((rigid[:3,3]-bottle[:3,3])@inward)
        tilt=1000*(extent(rigid)-extent(bottle))-translation
        rear_term=1000*(edge-initial_edge)
        change=1000*((edge-extent(bottle))-(initial_edge-initial_extent))
        if not np.isclose(change,palm_term+translation+tilt+rear_term,rtol=0,atol=1e-8):
            raise ValueError('gap decomposition mismatch')
        rows.append(dict(relative_deg=float(np.degrees(dr.magnitude())),
                         palm_mm=float(palm_term),relative_translation_mm=float(translation),
                         relative_rotation_mm=float(tilt),rear_mm=float(rear_term),
                         gap_change_mm=float(change),
                         slip_mm=float(1000*np.linalg.norm(actual[:3,3]-relative[:3,3])),
                         # Signed projected gap is not a 3-D collision verdict.
                         projected_gap_mm=float(1000*(edge-extent(bottle))),
                         rigid_gap_mm=float(1000*(edge-extent(rigid)))))
    return rows


def audit(folder):
    trace=list(map(json.loads,(folder/'trace.jsonl').read_text().splitlines()))
    start=94+next(r['step'] for r in trace if r['attached'])
    poses=np.load(folder/'poses.npy')
    with np.load(folder/'movie.npz') as movie, np.load(folder/'geometry.npz') as g:
        assert len(poses)==len(movie['action'])+1
        assert movie['held'][start-14:start].all()
        rows=movement(poses,g,start)
    assert rows[0]['slip_mm']<1e-6 and rows[0]['relative_deg']<1e-6
    return rows
