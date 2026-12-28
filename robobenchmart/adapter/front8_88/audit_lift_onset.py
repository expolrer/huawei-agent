"""Offline first-lift diagnostic for completed fixed-station development pairs."""
from pathlib import Path
import json
import numpy as np
from lift_path import kinematics
from scipy.spatial.transform import Rotation


def origin_comparison(folder, trace_row, dwell, actual, tip):
    shift=np.load(folder.parents[1]/'lift.npy')[1].astype(float)
    last=dwell[-1,:7].astype(float)
    np.testing.assert_allclose(dwell[:,:7],np.broadcast_to(last,(8,7)),rtol=0,atol=1e-7)
    measured=actual[:7].astype(float)
    def bounded(origin):
        # Eight stationary ticks reset velocity, not the last drive position.
        return last+np.clip(np.clip((origin+shift-last)*20,-.9,.9),-.125,.125)/20
    np.testing.assert_allclose(last+shift,trace_row['raw'][:7],rtol=0,atol=2e-7)
    np.testing.assert_allclose(bounded(last),trace_row['limited'],rtol=0,atol=2e-7)
    def delta(q):
        return np.round(1000*(tip(q)-tip(measured)),5).tolist()
    return dict(dwell_error_mm=delta(last),original_mm=delta(bounded(last)),
                measured_origin_mm=delta(bounded(measured)),
                tracking_ok=bool(np.max(abs(last-measured))<.01))


def onset(folder, fk, compare=False):
    start=json.loads((folder/'start.json').read_bytes())
    mount=np.array(start['mount'])
    def tip(q):
        return mount[:3,:3]@fk(q[:7].astype(float))[0]+mount[:3,3]
    trace=list(map(json.loads,(folder/'trace.jsonl').read_text().splitlines()))
    assert [v['step'] for v in trace]==list(range(len(trace)))
    attach=next((v['step'] for v in trace if v['attached']),None)
    if attach is None:
        return dict(attached=False)
    # Preparation and the stationary grip dwell do not occur in the policy trace.
    n=86+attach+8
    with np.load(folder/'post_step.npz') as post,np.load(folder/'movie.npz') as movie:
        measured=post['after']
        drive=movie['action']
        clearance=movie['clearance']
        assert len(drive)-len(measured) in (0,1) and len(measured)>=n
        assert movie['held'][n-14:n].all()
        first=n-14
        assert first>=86 and trace[attach]['held']==6
        np.testing.assert_allclose(movie['clearance'][n-1],trace[attach]['clearance'],rtol=0,atol=1e-7)
        edge=movie['clearance'].astype(float)
        def change(i,j):
            return round(float(1000*(edge[j]-edge[i])),4)
        contact=dict(first_hold_mm=np.round(1000*tip(measured[first]),4).tolist(),
                     bind_mm=np.round(1000*tip(measured[n-1]),4).tolist(),
                     approach_delta_mm=change(85,first-1),
                     grip_delta_mm=change(first-1,n-9),
                     dwell_delta_mm=change(n-9,n-1))
        np.testing.assert_allclose(tip(measured[85]),np.array(start['links']['gripper_link'])[:3,3],atol=1e-5,rtol=0)
        if compare:
            contact['origin']=origin_comparison(folder,trace[attach],drive[n-8:n],measured[n-1],tip)
        end=min(n+8,len(measured))
        count=end-n
        if count:
            np.testing.assert_allclose(drive[n:end,:7],[r['limited'] for r in trace[attach:attach+count]],atol=1e-6,rtol=0)
        def delta(q):
            return np.round(1000*(tip(q[end-1])-tip(q[n-1])),4).tolist()
        q0,q1=measured[n-1,:7].astype(float),measured[end-1,:7].astype(float)
        rotation=mount[:3,:3]@fk(q1)[1]@fk(q0)[1].T@mount[:3,:3].T
        rotation=Rotation.from_matrix(rotation)
        # Shelf +Y is inward. Bound how much rotation alone can change the
        # support function along Y, without assuming a particular grasp point.
        lever=np.linalg.norm(rotation.as_matrix()[1]-np.eye(3)[1])
        gap=1000*float(clearance[end-1]-clearance[n-1])
        mismatch=-gap-1000*(tip(q1)-tip(q0))[1]
        foot_delta=tip(q1)-rotation.apply(tip(q0))
        return dict(**contact,attached=True,step=attach,completed=count,drive_mm=delta(drive),
                    measured_mm=delta(measured),clearance_delta_mm=round(gap,4),
                    rotation_deg=round(float(np.degrees(rotation.magnitude())),5),
                    rigid_start_foot_mm=np.round(1000*foot_delta,4).tolist(),
                    required_radius_mm=round(abs(mismatch)/lever,2) if lever>1e-9 else None,
                    unconfirmed_actions=len(drive)-len(measured))


def audit(root,run,compare=False):
    assert run in ('fixed_base01','fixed_route01')
    if compare and run!='fixed_base01':
        raise ValueError('origin comparison requires the unmodified baseline lift')
    folder=root/'front400_v2/dev_controls'/run
    plan=json.loads((folder/'protocol.json').read_bytes())
    fk,_=kinematics(root)
    for job in plan['rows']:
        i=job['id']
        dirs=[folder/c/'lift8'/f'{i:03}' for c in plan['conditions']]
        if not all((d/'result.json').exists() for d in dirs):
            continue
        for scale,d in enumerate(dirs,1):
            result=json.loads((d/'result.json').read_bytes())
            assert json.loads((d/'station.json').read_bytes())['job']==job
            if not result['passed']:
                assert result['id']==i
            if not (d/'start.json').exists():
                assert not result['passed']
                continue
            yield dict(id=i,sku=job['sku'],scale=scale,passed=result['passed'],**onset(d,fk,compare))


if __name__=='__main__':
    for row in audit(Path.cwd(),'fixed_base01'):
        if not row['passed'] or row['sku'] in ('CherrySodaCan','MilkCoffeeCan'):
            print(json.dumps(row))
