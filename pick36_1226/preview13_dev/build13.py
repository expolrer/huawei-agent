"""Build an isolated wide04 controller from the frozen scoring program, keeping its physical gates."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

IDS = [0, 1, 2, 28, 29, 30, 31, 32]
WIDE = '87787c5b0e4f38bd9063b3a06cb54ece9dc3d6210738a7079b16f76a9a642db6'
BASE = '3846e8615f13d5fca5d7c0c27d195bd625f2617a9e0a3118a81443b707cd960d'
WEIGHT = '7055647c5fc53718974f3ce2ae6eb5172547cdc01a46fb0467776a0548f0c361'
MODES = ('expert', 'baseline', 'preview')


def jobs(pick):
    data = (pick/'wide04/attempts.json').read_bytes()
    assert sha256(data).hexdigest() == WIDE
    rows = sorted((r for r in json.loads(data) if r['id'] in IDS and r['scale'] == 1),
                  key=lambda r: r['id'])
    assert [r['id'] for r in rows] == IDS
    plan = []
    action = []
    for r in rows:
        assert r['sku'] == r['id'] and r['count'] == 210 and r['seed'] == 2026150000 + r['id']
        trace = pick/r['source']/'motion.npz'
        assert sha256(trace.read_bytes()).hexdigest() == r['sha']
        with np.load(trace) as z:
            lane, = np.flatnonzero(z['seed'] == r['seed'])
            assert z['sku'][lane] == r['id'] and z['count'][lane] == 210
            action.append(z['action'][:,lane])
        plan.append({k:r[k] for k in ('sku','seed','scale','id')})
    expert = np.stack(action, axis=1)
    assert expert.shape == (210,8,8) and np.isfinite(expert).all()
    return plan, expert


def build(base, mode):
    assert __debug__ and mode in MODES and sha256(base.encode()).hexdigest() == BASE
    head = base.index('   chunk=policy88(')
    end = base.index('  actions[t]=last')
    if mode == 'expert':
        body = """   assert batch['tag']=='dev_expert'
  last=expert88[t].copy()
  assert np.isfinite(last).all() and np.all((last[:,7]>=0.) & (last[:,7]<=.100001))
"""
    elif mode == 'baseline':
        body = base[head:end]
    else:
        body = """   chunk=policy88(eye,hist['state'][-1][:,:8])
   if t==0: issue88=controller(last[:,:7])
   plan88=issue88(chunk)
  hist['raw_policy'].append(chunk[:,t%6].astype(np.float64))
  last=plan88[t%6].copy()
"""
    out = base[:head]+body+base[end:]
    if mode == 'expert':
        before = "policy88=make_policy(ck88,'cuda')"
        after = """assert sha(run/'expert.npy')==batch['expert_sha']
expert88=np.load(run/'expert.npy',allow_pickle=False)
assert expert88.shape==(210,8,8)"""
        out = out.replace(before, after).replace("policy_sha=batch['weights']", "policy_sha=None")
        assert 'policy88(' not in out
    if mode == 'preview':
        out = out.replace("wb=home/'watch12'", """assert sha(run.parent/'online13.py')==batch['online']
sys.path.insert(0,str(run.parent))
from online13 import controller
wb=home/'watch12'""")
    assert mode != 'baseline' or out == base
    assert out[out.index('  actions[t]=last'):out.index(" fp=dest/")] == base[end:base.index(" fp=dest/")]
    compile(out, mode+'.py', 'exec')
    return out
