"""4090 only: paired development test, then four precommitted groups, with separate receipts."""
from contextlib import ExitStack
from pathlib import Path
from hashlib import sha256
import fcntl
import json
import sys
import time

import numpy as np

D = Path(__file__).resolve().parent
PICK = D.parent
PRE = PICK / 'preview13_dev'
WB = PICK.parent / 'watch12'
EVAL = D / 'closed_eval'
WORKER = D / 'rollout14.py'


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def publish(path, value):
    if path.exists():
        assert read(path) == value, path
        return
    tmp = path.with_suffix('.pending.' + str(time.time_ns()))
    with tmp.open('x') as f:
        json.dump(value, f, indent=1, allow_nan=False)
    tmp.rename(path)


assert __debug__ and D.name == 'terminal14' and PICK.name == 'pick36_1226'
assert sha(PRE/'dev13.py') == '6f1b655bc38651d79ae1b69cf71a5dfd625ed9f934ea734195b348f1991b0cca'
assert sha(WB/'supervise.py') == '2877514f6deaa52df117f0f69f51838b4d936c9069596505c32df1605990b641'
assert sha(WB/'protocol.py') == 'c969f673c5f23c2fd97601a6f884632ac30b3fd4b782ca91a83078c3c733c3dd'
sys.path[:0] = [str(D), str(PRE), str(WB)]
import dev13
import supervise
from online14 import REST
from build13 import WEIGHT, IDS


def guard():
    assert not any((D/k).exists() for k in ('PAUSE','BUILDING','MIGRATING','stop'))
    assert not any(D.glob('*/stop')) and not any(D.glob('*/job.json'))
    supervise.check()
    return dev13.check()


def generate():
    assert sha(PRE/'preview.py') == '8f3d7d52dad067ce76e1b05631f9d3f803fba140597fac0198a39b21c4f15f01'
    base = (PRE/'preview.py').read_text()
    new = base.replace('online13', 'online14').replace('   plan88=issue88(chunk)',
        """   plan88,terminal88=issue88(chunk,hist['state'][-1][:,:7])
  hist['terminal'].append(terminal88.copy())""")
    new = new.replace("if (wb/'PAUSE').exists()", "if (run.parent/'PAUSE').exists() or (wb/'PAUSE').exists()")
    assert new.count('terminal88') == 2 and new.count("policy88(eye,hist['state'][-1][:,:8])") == 1
    assert new[new.index('  actions[t]=last'):new.index(' fp=dest/')] == base[base.index('  actions[t]=last'):base.index(' fp=dest/')]
    compile(new, 'rollout14.py', 'exec')
    return new


def design():
    src = read(WB/'design.json')
    assert src['holdout']==[3,10,15,21,26,34] and len(src['fit'])==267
    fit = {r['sku'] for r in src['fit']}
    assert fit == set(range(36))-set(src['holdout']) and {r['sku'] for r in src['val']}==fit
    auth = read(WB/'qualified.json')
    for folder in sorted({r['folder'] for r in src['fit']}):
        path = dev13.QA / folder / 'motion.npz'
        assert sha(path) == auth['motion'][folder]
        with np.load(path) as m:
            envs = [r['env'] for r in src['fit'] if r['folder']==folder]
            assert np.all(m['labels'][-10:]=='hold')
            assert (m['action'][-10:,envs,:7] == REST).all()
    prior = [r for g in src['eval'] for r in g['rows']]
    used = {r['seed'] for r in prior + src['val'] + read(PICK/'wide04/attempts.json') + read(dev13.QA/'c05_attempts.json')}
    new = [dict(sku=k,id=140000+j*36+k,seed=824140001+j*36+k,scale=1+j%2)
           for j in range(6) for k in range(36)]
    assert not used.intersection(r['seed'] for r in new)
    groups = {label:[r for g in src['eval'] if g['name']==label for r in g['rows']]
              for label in ('fit_start','test40')}
    groups.update(new_seen=[r for r in new if r['sku'] in fit],
                  new_unseen=[r for r in new if r['sku'] not in fit])
    assert {k:len(v) for k,v in groups.items()} == src['counts']
    assert len({r['seed'] for rs in groups.values() for r in rs})==523
    batches = [dict(name=k, rows=groups[k][i:i+8]) for i in range(0,267,8)
               for k in ('fit_start','new_seen','new_unseen','test40') if i<len(groups[k])]
    assert len(batches)==67
    return dict(counts=src['counts'], eval=batches, holdout=src['holdout'],
                regression=['fit_start','test40'], fresh=['new_seen','new_unseen'])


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
            assert r['frames']==int(m['count'][e]) and r['frames']>0
            if r['ok']:
                assert r['frames']==210 and r['phase']=='hold' and r['grasped'] and r['extracted']
                assert not r['events'] and m['force'][:,e].max()<=50 and m['both'][130:,e].min()>=6
                assert m['hand_deg'][-6:,e].max()<=.5 and m['clearance'][-6:,e].min()>=.017
                assert m['other_disp'][:,e].max()<=.003 and m['other_deg'][:,e].max()<=1
            else:
                assert r['reason']
    return result


def batch(d, job, locks):
    guard()
    assert sha(WORKER)==job['sha'] and sha(D/'online14.py')==job['online']
    if not d.exists():
        d.mkdir()
        dev13.simulate(d,job,locks)
    assert read(d/('done_'+job['tag']+'.json'))==job
    log=(d/'kit.log').read_text(errors='replace')
    assert 'POSE_PASS' in log and 'CLOSED_LOOP_DONE '+str(len(job['groups'])) in log
    assert not any(s in log for s in ('[Error]','will miss interactions','buffer overflow','out of memory','CUDA error','Traceback (most recent call last)'))
    return [(d/f'trial_{j:03}',validate(d/f'trial_{j:03}',job,g)) for j,g in enumerate(job['groups'])]


def main():
    assert sys.argv[1:] in (['--check'], ['--run'])
    with ExitStack() as stack:
        locks=[]
        for f in [WB/'supervise.lock']+[PICK/(k+'.lock') for k in ('pack12','corpus05','plan','audit','collector_0','collector_1')]:
            lock=stack.enter_context(f.open('r+'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(lock)
        common=guard()
        assert (PRE/'run.log').read_text().strip().endswith('DEVELOPMENT_ONLY --run')
        src=generate()
        des=design()
        rows,_=dev13.jobs(PICK)
        common.update(file=str(WORKER),sha=sha256(src.encode()).hexdigest(),online=sha(D/'online14.py'),
                      runner=sha(Path(__file__)),panel=sha256(json.dumps(des,sort_keys=True).encode()).hexdigest())
        print('PIN',common,flush=True)
        if sys.argv[1:] == ['--check']:
            return
        if not WORKER.exists():
            with WORKER.open('x') as f:
                f.write(src)
        assert sha(WORKER)==common['sha']
        publish(D/'plan.json',dict(contract=common,design=des,dev=rows))
        job=dict(common,tag='dev_terminal14',groups=[rows],finish=True)
        (trial,result),=batch(D/'dev',job,locks)
        with np.load(PRE/'expert/trial_000/motion.npz') as ref,np.load(trial/'motion.npz') as m:
            for k in ('offsets','seed','sku'):
                np.testing.assert_array_equal(ref[k],m[k])
            np.testing.assert_array_equal(ref['state'][0],m['state'][0])
            a,b=ref['start_stock'].astype(float),m['start_stock'].astype(float)
            mm=np.linalg.norm(a[:,:,:3]-b[:,:,:3],axis=-1)*1000
            q,v=a[:,:,3:],b[:,:,3:]
            deg=2*np.degrees(np.arccos(np.clip(abs((q*v).sum(-1))/(np.linalg.norm(q,axis=-1)*np.linalg.norm(v,axis=-1)),0,1)))
            assert mm.max()<1 and deg.max()<.5
            print('DEV',result['sha'],mm.max(),deg.max(),m['terminal'].sum(0),[(r['sku'],r['ok'],r['reason']) for r in result['rows']],flush=True)
        if sum(r['ok'] for r in result['rows'])<=2 or not all(r['extracted'] for r in result['rows']):
            print('DEV_NOT_IMPROVED',flush=True)
            return
        EVAL.mkdir(exist_ok=True)
        supervise.EVAL=EVAL
        for i in range(0,67,4):
            indices=range(i,min(i+4,67))
            job=dict(common,tag='panel14_'+str(i),groups=[supervise.padded(des['eval'][k]) for k in indices],finish=True)
            for index,(trial,result) in zip(indices,batch(D/f'run{i:03}',job,locks)):
                rows=[r for r in result['rows'] if not r.get('padding')]
                label=des['eval'][index]['name']
                supervise.compare_starts(trial,rows,label)
                publish(EVAL/f'batch{index:03}.json',dict(name=label,contract=common,source=str(trial),motion_sha=result['sha'],rows=rows))
            n=supervise.aggregate(des,common)
            print('RECEIPTS',i,n,flush=True)
        assert n==523 and read(EVAL/'rates.json')['complete']
        print('PANEL_DONE',sha(EVAL/'rates.json'),flush=True)


if __name__=='__main__':
    main()
