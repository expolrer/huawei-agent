"""Decompose lateral error before closure, in the initial target frame (mm)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'code.fSViFJ9m')
from lift_path import kinematics


def analyze(folder, fk):
    start = json.loads((folder/'start.json').read_bytes())
    mount = np.asarray(start['mount'])
    assert start['start'] == 86

    def xyz(q):
        return (mount @ np.r_[fk(np.asarray(q[:7]))[0], 1])[:3]*1000

    trace = [json.loads(line) for line in (folder/'trace.jsonl').read_text().splitlines()]
    with np.load(folder/'movie.npz') as movie:
        states = movie['state'][86:]
        actions = movie['action'][86:]
    np.testing.assert_allclose(xyz(states[0]), np.array(start['links']['gripper_link'])[:3,3]*1000, atol=.01)
    # state[t] precedes action[t]; exclude the last attempted command without a successor.
    n = min(len(states)-1, next((i for i,r in enumerate(trace) if r['jaw']<0),len(trace)))
    assert n > 0 and [r['step'] for r in trace[:n]] == list(range(n))
    raw = np.array([xyz(r['raw']) for r in trace[:n]])
    limited = np.array([r['limited'] for r in trace[:n]])
    np.testing.assert_allclose(actions[:n,:7], limited, atol=3e-7, rtol=0)
    sent = np.array([xyz(q) for q in limited])
    measured = np.array([xyz(q) for q in states[1:n+1]])
    terms = np.column_stack((raw[:,0], sent[:,0]-raw[:,0], measured[:,0]-sent[:,0], measured[:,0]))
    np.testing.assert_allclose(terms[:,:3].sum(1),terms[:,3],atol=1e-8)
    return dict(case=start['case'], last=86+n, initial=round(float(xyz(states[0])[0]),4),
                peak_abs=np.abs(terms).max(0).round(4).tolist(), end=terms[-1].round(4).tolist(),
                peak_limit_frame=87+int(np.argmax(abs(terms[:,1]))))


if __name__ == '__main__':
    fk, _ = kinematics(Path.cwd())
    base = Path('front400_v2/transfer_dev01')
    for scale in ('transfer_nominal','transfer_double'):
        for folder in sorted((base/scale/'lift8').glob('???')):
            if (folder/'result.json').exists() and (folder/'start.json').exists():
                print(scale,folder.name,json.dumps(analyze(folder,fk),allow_nan=False))
