"""Three isolated wide04 controls. Run only after watch12 released the qualification pipeline."""
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PICK = HERE.parent
ROOT = PICK.parent
WB = ROOT/'watch12'
SPLIT = ROOT/'split88_1226'
QA = PICK/'pack12'
WORKER = PICK/'sim_4090.py'


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


assert __debug__ and HERE.name == 'preview13_dev' and PICK.name == 'pick36_1226'
assert sha(HERE/'build13.py') == 'f78e5d83a6273e2031f35eb9e2cb513ceeb0272eccecb938758b4f57df8afb48'
assert sha(SPLIT/'lease.py') == '3ec643969ef8f3bd6e633ed921b46d8e7076d4195c7ade4fca1545b4e677824e'
sys.path[:0] = [str(HERE), str(SPLIT)]
import lease
from build13 import jobs, build, WEIGHT, BASE, MODES, IDS


def check():
    lease.guard()
    assert not any((d/f).exists() for d in (PICK, ROOT, HERE, QA, SPLIT, WB, ROOT/'watch88_1227')
                   for f in ('PAUSE','MIGRATING','BUILDING','stop'))
    assert not any(PICK.glob('*/job.json')) and not any(HERE.glob('*/job.json'))
    assert not any(HERE.glob('*/stop')) and not any(QA.glob('*/stop'))
    assert not any((PICK/w/'stop').exists() for w in ('d04_0','d04_1','c05_0','c05_1','r05_0','r05_1'))
    assert (SPLIT/'dex4090_start05.log').read_text().strip().endswith('BLOCKED_COLLECTION')
    assert read(ROOT/'watch88_1227/status.json')['state']=='qa_issue'
    assert read(WB/'status.json')['state']=='complete'
    result=read(WB/'closed_eval/rates.json')
    assert result['complete'] and result['contract']['weights']==WEIGHT
    assert {k:g['n'] for k,g in result['groups'].items()}==dict(fit_start=267,new_seen=180,new_unseen=36,test40=40)
    assert len(list((WB/'closed_eval').glob('batch???.json')))==67
    assert sha(WB/'qualified.json')=='9fc6a6b7e9c9d2845142b6e17fe0e5e58a4824e707b9dd2ad90ca69f88ade433'
    auth=read(WB/'qualified.json')
    assert auth['verified']==400 and auth['replayed']==40 and auth['review']==sha(QA/'review.json')
    assert read(QA/'review.json')['exact'] and auth['stage']==sha(ROOT/'work/portable/hybrid/yam108.usda')
    assert sha(QA/'plan.json')=='4c0301f13a75929104537c477a2c45449b4507398968ccd6b92f4c52d19fa129'
    assert read(QA/'plan.json')['original']==sha(PICK/'corpus05/plan.json')
    assert all(sha(PICK/k)==v for k,v in read(QA/'plan.json')['pins'].items())
    assert sha(WORKER)=='57d6d26bac9d8392d2462a1f57a44d51285d4d0105c854a42af7483283033f31'
    assert sha(HERE/'online13.py')=='499e8360cb14ea1f63d3b9de12fbc88592e98c1cb5bc3ebaf315b28196eaf421'
    assert sha(WB/'closed_loop.py')==BASE
    ck=read(WB/'model/finished.json')
    assert ck['sha']==WEIGHT==sha(WB/'model/best.pt') and ck['epoch']==123
    assert sha(WB/'dex_net.py')==ck['contract']['adapter']==result['contract']['adapter']
    assert sha(WB/'design.json')==auth['design']==ck['contract']['design']
    assert not set(IDS).intersection(read(WB/'design.json')['holdout'])
    return result['contract']


def simulate(d, job, locks):
    with lease.lease(job['tag'], 8400) as (gpu,start):
        check()
        with (d/'kit.log').open('xb') as log:
            cmd=['nice','-n','7',sys.executable,'-Bu',str(WORKER),'8','pick',str(d),'0']
            p=subprocess.Popen(cmd, cwd=PICK, env=lease.env(), stdout=log, stderr=subprocess.STDOUT,
                               pass_fds=tuple(f.fileno() for f in locks+[gpu]))
            try:
                print('BOOT', d, p.pid, flush=True)
                for _ in range(330):
                    assert p.poll() is None, p.returncode
                    if 'PICK_READY' in (d/'kit.log').read_text(errors='replace'):
                        break
                    time.sleep(2)
                else:
                    raise TimeoutError(d)
                pose=read(d/'pose2.json')
                assert pose['card']==2 and pose['N']==8 and pose['stage']==job['scene']
                assert '4090' in pose['gpu'] and pose['drift_mm']<3
                lease.ready(start)
                check()
                with (d/'pending.json').open('x') as fp:
                    json.dump(job,fp,allow_nan=False)
                (d/'pending.json').rename(d/'job.json')
                print('SENT',job['tag'],p.pid,flush=True)
                assert p.wait()==0
            finally:
                if p.poll() is None:
                    (d/'stop').touch(exist_ok=True)
                    p.wait()


def verify(d,job,mode,expert):
    assert read(d/('done_'+job['tag']+'.json'))==job
    log=(d/'kit.log').read_text(errors='replace')
    assert 'POSE_PASS' in log and 'CLOSED_LOOP_DONE 1' in log
    assert not any(s in log for s in ('[Error]','will miss interactions','buffer overflow','out of memory','CUDA error','Traceback (most recent call last)'))
    trial=d/'trial_000'
    rec=read(trial/'results.json')
    assert rec['tag']==job['tag'] and rec['collector']==job['sha'] and rec['stage']==job['scene']
    assert rec['policy_sha']==(None if mode=='expert' else WEIGHT)
    assert (rec['physics_hz'],rec['control_hz'])==(240,20) and rec['stream']
    assert rec['sha']==sha(trial/'motion.npz') and len(rec['rows'])==8
    with np.load(trial/'motion.npz') as z:
        assert np.array_equal(z['sku'],IDS) and np.array_equal(z['seed'],np.array(IDS)+2026150000)
        initial=z['state'][0]
        np.testing.assert_array_equal(initial,np.tile(initial[:1],(8,1)))
        if mode=='expert':
            np.testing.assert_array_equal(z['action'],expert[:len(z['action'])])
        else:
            assert z['raw_policy'].shape==z['action'].shape and np.isfinite(z['raw_policy']).all()
        for e,(r,j) in enumerate(zip(rec['rows'],job['groups'][0])):
            assert all(r[k]==v for k,v in j.items()) and r['frames']==int(z['count'][e])
            assert not r['ok'] or (r['frames']==210 and r['grasped'] and r['extracted'] and r['phase']=='hold')
        if mode!='expert':
            with np.load(HERE/'expert/trial_000/motion.npz') as orig:
                np.testing.assert_array_equal(z['offsets'],orig['offsets'])
                np.testing.assert_array_equal(initial,orig['state'][0])
                a,b=z['start_stock'].astype(float),orig['start_stock'].astype(float)
                mm=np.linalg.norm(a[:,:,:3]-b[:,:,:3],axis=-1)*1000
                q,v=a[:,:,3:],b[:,:,3:]
                deg=2*np.degrees(np.arccos(np.clip(abs((q*v).sum(-1))/(np.linalg.norm(q,axis=-1)*np.linalg.norm(v,axis=-1)),0,1)))
                print('pair max mm/deg',mm.max(),deg.max(),flush=True)
                assert mm.max()<1 and deg.max()<.5
    print(mode,rec['sha'],[(r['sku'],r['grasped'],r['extracted'],r['ok'],r['frames'],r['reason']) for r in rec['rows']],flush=True)


def main():
    assert sys.argv[1:] in (['--check'],['--run'])
    with ExitStack() as stack:
        locks=[]
        for f in [WB/'supervise.lock']+[PICK/(k+'.lock') for k in ('pack12','corpus05','plan','audit','collector_0','collector_1')]:
            lock=stack.enter_context(f.open('r+'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(lock)
        common=check()
        rows,expert=jobs(PICK)
        for mode in MODES:
            check()
            d=HERE/mode
            worker=HERE/(mode+'.py')
            source=build((WB/'closed_loop.py').read_text(),mode)
            digest=sha256(source.encode()).hexdigest()
            job=dict(common,tag='dev_'+mode,groups=[rows],finish=True,file=str(worker),sha=digest,
                     online=sha(HERE/'online13.py'),dev_only=True)
            print(mode,digest,flush=True)
            if sys.argv[1]=='--check':
                continue
            if not worker.exists():
                with worker.open('x') as f:
                    f.write(source)
            assert sha(worker)==digest
            fresh=not d.exists()
            if fresh:
                d.mkdir()
                if mode=='expert':
                    with (d/'expert.npy').open('xb') as f:
                        np.save(f,expert,allow_pickle=False)
            if mode=='expert':
                np.testing.assert_array_equal(expert,np.load(d/'expert.npy',allow_pickle=False))
                job['expert_sha']=sha(d/'expert.npy')
            if fresh:
                simulate(d,job,locks)
            verify(d,job,mode,expert)
        print('DEVELOPMENT_ONLY',sys.argv[1],flush=True)


if __name__=='__main__':
    main()
