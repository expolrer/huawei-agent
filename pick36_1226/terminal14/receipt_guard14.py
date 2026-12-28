"""Resume only the original terminal14 panel. Preserve inactive lanes as failed attempts."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import fcntl
import json
import sys

import numpy as np

D = Path(__file__).resolve().parent
assert __debug__ and D.name == 'terminal14'
assert sha256((D/'terminal14.py').read_bytes()).hexdigest() == 'fb1c3fa7398714b693e508c8b14fd89605c04bb0e4abd4650b665288f13ffef5'
import terminal14 as t
from terminal14 import EVAL, PICK, WB, WORKER, REST, WEIGHT, read, sha, publish, supervise

PLAN = '9737de46c0001635e32add3d4e5af36aa593719e573ebe17bd608ed8b919b693'
STOPPED = '3c4cea01a8ff63bb5e0afcd723dde2ad0912acfe27141d78427c690773cac5ea'
INITIAL = 'f2486aaef74ff9665152b1c30f7cd2fd8ed4fde9974f4ad9f5619979e0b33c67'


def check_rejected(trial, m, r, e):
    assert r['frames']==0 and m['count'][e]==0 and r['phase']=='start'
    assert r['reason']=='unstable_start' and not r['events']
    assert all(r[k] is False for k in ('ok','grasped','extracted'))
    assert not any(k in r for k in ('first_grip','first_clear','first_tracking_error'))
    with np.load(trial/'stations.npz') as st:
        orig = st['original'][e]
        pose = st['settled'][e]
        assert pose.shape==orig.shape==(108,7) and np.isfinite([orig,pose]).all()
        np.testing.assert_array_equal(pose,m['start_stock'][e])
        np.testing.assert_array_equal(st['requested'][e],st['standby'][e])
        assert (m['issued_dofs'][:,e]==st['requested'][e]).all()
        dist=np.linalg.norm(pose[:,:3]-orig[:,:3],axis=1)
        tilt=np.rad2deg(np.arccos(np.clip(1-2*(pose[:,3]**2+pose[:,4]**2),-1,1)))
        assert dist.max()>.003 or tilt.max()>1.
        print('START_REJECT', trial, e, r['id'], int(dist.argmax()), float(dist.max()),
              int(tilt.argmax()),float(tilt.max()),sha(trial/'stations.npz'),flush=True)


# Keep the positive-count path identical to terminal14.validate.
def validate(trial, job, group):
    result = read(trial/'results.json')
    assert result['sha']==sha(trial/'motion.npz') and result['tag']==job['tag']
    assert (result['policy_sha'],result['collector'],result['stage'])==(WEIGHT,job['sha'],job['scene'])
    assert result['stream'] and (result['physics_hz'],result['control_hz'])==(240,20)
    assert len(result['rows'])==len(group)==8
    with np.load(trial/'motion.npz') as m:
        q = m['state'][0]
        assert (q==q[:1]).all() and (m['frame_index']==np.arange(len(m['frame_index']))).all()
        assert m['action'].shape == m['raw_policy'].shape and np.isfinite(m['raw_policy']).all()
        assert not m['terminal'][:198].any()
        assert m['seed'].tolist()==[r['seed'] for r in group] and m['sku'].tolist()==[r['sku'] for r in group]
        assert np.allclose(m['goal'], REST, atol=1.e-10,rtol=0)
        for e,(r,expect) in enumerate(zip(result['rows'],group)):
            assert r['env']==e and all(r[k]==v for k,v in expect.items())
            assert r['frames']==int(m['count'][e]) and 0<=r['frames']<=len(m['frame_index'])<=210
            if r['frames']==0:
                check_rejected(trial,m,r,e)
                continue
            if r['ok']:
                assert r['frames']==210 and r['phase']=='hold' and r['grasped'] and r['extracted']
                assert not r['events'] and m['force'][:,e].max()<=50 and m['both'][130:,e].min()>=6
                assert m['hand_deg'][-6:,e].max()<=.5 and m['clearance'][-6:,e].min()>=.017
                assert m['other_disp'][:,e].max()<=.003 and m['other_deg'][:,e].max()<=1
            else:
                assert r['reason']
    return result


def resume(commit):
    assert sha(D/'plan.json')==PLAN and sha(D/'run.log')==STOPPED
    assert sha(D/'run028/trial_001/results.json')=='5864349fae7220c724781e640ed54a9e217566033d3bccd35f4f9ceacb9a7986'
    assert sha(D/'run028/trial_001/stations.npz')=='682de538be90fb1fa2f23d13509577e5adb1ad48192746ab647bfce1299a5c9c'
    with ExitStack() as stack:
        locks=[]
        for f in [WB/'supervise.lock']+[PICK/(k+'.lock') for k in ('pack12','corpus05','plan','audit','collector_0','collector_1')]:
            lock=stack.enter_context(f.open('r+'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(lock)
        common=t.guard()
        des=t.design()
        common.update(file=str(WORKER),sha=sha256(t.generate().encode()).hexdigest(),online=sha(D/'online14.py'),
                      runner=sha(D/'terminal14.py'),panel=sha256(json.dumps(des,sort_keys=True).encode()).hexdigest())
        assert read(D/'plan.json')==dict(contract=common,design=des,dev=t.dev13.jobs(PICK)[0])
        assert sha(D/'dev/trial_000/motion.npz')=='30a2814fff9da56cbc8d18c0ee0cd18a89c154853afd7e9b2963a33ec2b23a8d'
        assert (t.PRE/'run.log').read_text().strip().endswith('DEVELOPMENT_ONLY --run')
        dev=dict(common,tag='dev_terminal14',groups=[read(D/'plan.json')['dev']],finish=True)
        assert (D/'dev').is_dir() and 'DEV 30a2814fff9d' in (D/'run.log').read_text()
        (_,result),=t.batch(D/'dev',dev,locks)
        assert all(r['ok'] and r['extracted'] for r in result['rows'])
        snap=D/'receipt_guard14.json'
        if not snap.exists():
            assert sha(EVAL/'rates.json')==INITIAL and not (D/'run032').exists()
            assert len(list(EVAL.glob('batch???.json')))==28
        else:
            assert read(snap)['validator']==sha(Path(__file__))
        supervise.EVAL=EVAL
        t.validate=validate
        for i in range(0,67,4):
            indices=range(i,min(i+4,67))
            job=dict(common,tag='panel14_'+str(i),groups=[supervise.padded(des['eval'][k]) for k in indices],finish=True)
            d=D/f'run{i:03}'
            if i<=28:
                assert d.is_dir()
            elif not commit and not d.exists():
                break
            trials=t.batch(d,job,locks)
            for index,(trial,result) in zip(indices,trials,strict=True):
                rows=[r for r in result['rows'] if not r.get('padding')]
                label=des['eval'][index]['name']
                supervise.compare_starts(trial,rows,label)
                receipt=dict(name=label,contract=common,source=str(trial),motion_sha=result['sha'],rows=rows)
                path=EVAL/f'batch{index:03}.json'
                if i<28 or path.exists():
                    assert read(path)==receipt
                elif commit:
                    if not snap.exists():
                        assert index==28 and sha(EVAL/'rates.json')==INITIAL
                        publish(snap,dict(validator=sha(Path(__file__)),previous=read(EVAL/'rates.json'),
                                          plan=PLAN,prior_log=STOPPED,prior_rates=INITIAL))
                    publish(path,receipt)
            if commit and i>=28:
                n=supervise.aggregate(des,common)
                print('RECEIPTS',i,n,flush=True)
            else:
                print('CHECK',i,flush=True)
        if commit:
            assert n==523 and read(EVAL/'rates.json')['complete']
            print('PANEL_DONE',sha(EVAL/'rates.json'),flush=True)


if __name__=='__main__':
    assert sys.argv[1:] in (['--check'],['--resume'])
    resume(sys.argv[1]=='--resume')
