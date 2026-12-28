"""Measure matched wide perturbations without changing the running simulator."""
from pathlib import Path
import json
import numpy as np
from audit_post_station import reference, Rotation
from audit_wide import review


def audit(root, path):
    d = path.parent
    i = int(d.name)
    prior = root/'front400_v2/dev_settle01'
    old = prior/'lift8'/d.name
    row, profile, variation, bias, jitter = reference(root, i, prior)
    item = review(root, i)
    assert item == json.loads(path.read_bytes())
    if not (d/'start.json').exists():
        assert not item['passed']
        return item
    a, b = [json.loads((folder/'start.json').read_bytes()) for folder in (old, d)]
    assert a['case'] == b['case'] and b['actor'] == row['actor']
    np.testing.assert_allclose(b['start_q'], a['start_q'], atol=1e-5, rtol=0)
    assert a['links'].keys() == b['links'].keys() and len(b['links']) == 8
    def frames(start):
        return np.array([start['mount'], *[start['links'][k] for k in sorted(a['links'])]])
    delta = frames(b)-frames(a)
    np.testing.assert_allclose(delta[:,:3,:3], 0, atol=1e-5, rtol=0)
    item['foot_world_mm'] = ((np.array(b['foot'])-a['foot'])*1000).tolist()
    item['mount_shift_mm'] = (delta[0,:3,3]*1000).tolist()
    item['link_residual_mm'] = float(np.linalg.norm(
        delta[:,:3,3]+np.r_[variation,0], axis=1).max()*1000)
    if not (d/'post_step.npz').exists():
        assert not item['passed']
        return item
    line, = [s for s in (d.parents[1]/f'{i:03}.log').read_text().splitlines()
             if s.startswith('foot correction [')]
    c = np.fromstring(line.split('[')[1].split(']')[0], sep=' ')
    assert c.shape == (3,) and abs(c).max() < .03
    err = bias+jitter
    xy = profile['base_world_xyz'][:2]+c[:2]+err[:2]
    lift = profile['lift_m']+c[2]+err[3]
    rot = Rotation.from_rotvec([0,0,err[2]])*Rotation.from_quat(
        np.roll(profile['base_world_quaternion_wxyz'],-1))
    with np.load(d/'post_step.npz') as z, np.load(old/'post_step.npz') as p:
        body = np.vstack([z['before'], z['after'][:,8:]])
        np.testing.assert_allclose(z['before'], p['before'], atol=1e-5, rtol=0)
        np.testing.assert_allclose(z['after'][:86], p['after'][:86], atol=1e-5, rtol=0)
    angles = (rot.inv()*Rotation.from_quat(np.roll(body[:,-4:],-1,axis=1))).magnitude()
    item['lock_mm_deg_mm'] = [np.linalg.norm(body[:,-7:-5]-xy,axis=1).max()*1000,
                              np.rad2deg(angles.max()),abs(body[:,2]-lift).max()*1000]
    assert np.isfinite(item['lock_mm_deg_mm']).all()
    return item


if __name__ == '__main__':
    root = Path.cwd()
    rows = [audit(root,p) for p in sorted(root.glob('front400_v2/dev_wide01/lift8/*/wide_metrics.json'))]
    print(len(rows), [sum(r[k] for r in rows) for k in ('held6','clear17mm6','passed')])
    print([(r['id'], r['reason']) for r in rows if not r['passed']])
    for key in ('mount_shift_mm','foot_world_mm','link_residual_mm','lock_mm_deg_mm','alignment_mm'):
        values = [r[key] for r in rows if key in r]
        if values:
            print(key,len(values),np.max(np.abs(values),axis=0))
