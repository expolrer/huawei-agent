"""Validation only: independent tests of terminal alignment or pre-dwell braking."""
import concurrent.futures as cf
import csv, fcntl, json, os, shutil, subprocess as sp, sys
from pathlib import Path
import numpy as np
from dev_retime import sha

here=Path(__file__).resolve().parent
root=here.parent
data=root/'front400_v2'
prior=data/'dev_retrained01'
brake='--brake' in sys.argv[1:]
combined='--combined' in sys.argv[1:]
out=data/('dev_brake02' if brake else 'dev_terminal02')
if combined:
    assert brake
    out=data/'dev_combined01'
best='dd9a59f3b582be831c5b9eec12307a19e4e70b1035bc90cdec079b7645c3e060'


def plan():
    assert sha(data/'train_dwell01/best.pt')==best
    assert sha(data/'planned.csv')=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    assert sha(data/'gate.json')=='61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033'
    assert sha(prior/'lift.npy')=='316b403be7fc94e19aafe240fc3ca72b1b83beca75672997b040e228f4ea1d77'
    ids=list(range(40,400,50))
    rows=list(csv.DictReader((data/'planned.csv').open()))
    assert len({rows[i]['sku'] for i in ids if rows[i]['split']=='val'})==8
    if brake:
        ids=[i for i,row in enumerate(rows) if row['split']=='val']
        assert ids==[50*k+j for k in range(8) for j in range(40,45)]
        if '--run' in sys.argv:
            summary=json.loads((prior/'validation.json').read_bytes())
            assert summary['checkpoint_sha256']==best
            assert len(summary['trials'])==80
            assert {(r['id'],r['mode']) for r in summary['trials']}=={
                (i,m) for i in ids for m in ('c16','lift8')}
            for r in summary['trials']:
                assert sha(prior/r['mode']/f"{r['id']:03}"/'result.json')==r['sha256']
        else:
            ids=[i for i in ids if (prior/'lift8'/f'{i:03}'/'result.json').exists()]
            assert 92 in ids
    ref=np.load(root/'episode-000-agl3qvy9/ep_000.npz')
    end=ref['state'][265,:7]
    goal=ref['action'][264,:7]
    assert abs(goal-end).max()<np.deg2rad(.5)
    windows={}
    for i in ids:
        folder=prior/'lift8'/f'{i:03}'
        assert sha(folder/'station.json')==sha(data/'accepted'/f'{i:03}'/'station.json')
        with np.load(folder/'movie.npz') as z:
            if brake:
                held=np.flatnonzero(z['held'][86:])
                windows[i]=int(87+held[0]) if held.size else len(z['held'])
                continue
            q=z['state'][:,:7]
            cmd=z['action']
            ok=z['held'] & (z['clearance']>=.017)
            for t in range(92,len(q)):
                if (ok[t-6:t].all() and cmd[t-1,7]<0
                        and np.max(abs(q[t]-end))<=np.deg2rad(2)
                        and np.max(abs(cmd[t-1,:7]-end))<=np.deg2rad(2)
                        and np.max(abs(cmd[t-1,:7]-cmd[t-2,:7]))*20<=.2):
                    windows[i]=t
                    break
    assert list(windows)==ids
    return windows


def lane(gpu,items):
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',DEV_TERMINAL=str(int(not brake or combined)),DEV_BRAKE=str(int(brake)),
             DEV_COMBINED=str(int(combined)),DEV_LATCH='0',
             DEV_TRAIN_DWELL_SHA=best,DEV_DWELL='8',
             DEV_RESUME_CHUNKS='1',TMPDIR=str(out/'tmp'),XDG_CACHE_HOME=str(out/'cache'),
             CUDA_CACHE_PATH=str(out/'cache'))
    for i,t in items:
        assert shutil.disk_usage(out).free>55*2**30
        assert not sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip()
        with (out/f'{i:03}.log').open('xb') as log:
            sp.run([sys.executable,'-B',here/'dev_pair_worker.py',str(i),data,str(gpu),'lift8'],
                   env=env,stdout=log,stderr=sp.STDOUT,check=True,timeout=900,pass_fds=(lock.fileno(),))
        sub=Path('lift8')/f'{i:03}'
        result=json.loads((out/sub/'result.json').read_bytes())
        print(i,result,flush=True)
        assert sha(out/sub/'station.json')==sha(prior/sub/'station.json')
        if not brake:
            assert json.loads((out/sub/'terminal.json').read_bytes())['frame']==t
        with np.load(out/sub/'movie.npz') as new,np.load(prior/sub/'movie.npz') as old:
            for k in ('action','state','held','clearance'):
                assert len(new[k])>=t
                np.testing.assert_array_equal(new[k][:t],old[k][:t])
            if brake and len(new['action'])>t:
                assert new['held'][t-1]
                if combined:
                    trace=[json.loads(line) for line in (out/sub/'trace.jsonl').read_text().splitlines()]
                    overrides=[]
                    for prev,row in zip(trace,trace[1:]):
                        if row['jaw']!=row['raw'][7]:
                            assert row['held'] and row['raw'][7]>=0 and row['jaw']==prev['jaw']<0
                            overrides.append(row['step'])
                    if result['passed']:
                        assert new['held'][t-1:].all() and (new['action'][t-1:,7]<0).all()
                        assert (new['clearance'][-6:]>=.017).all()
                    print(i,'overrides',overrides,'terminal',(out/sub/'terminal.json').exists(),flush=True)
                v=np.diff(new['action'][t-2:t+5,:7].astype(float),axis=0)*20
                for j in range(1,len(v)):
                    if not new['held'][t+j-2]:
                        break
                    expected=v[j-1]-np.clip(v[j-1],-.125,.125)
                    np.testing.assert_allclose(v[j],expected,atol=2e-5,rtol=0)
        print(i,'verified prefix',t,flush=True)


if __name__=='__main__':
    if sys.argv[1:] in (['--check'],['--check','--brake'],['--check','--brake','--combined']):
        print(plan())
    else:
        assert sys.argv[1:] in (['--run'],['--run','--brake'],['--run','--brake','--combined'])
        lock=open(root/'collect.lock','a')
        fcntl.flock(lock,fcntl.LOCK_EX)
        windows=plan()
        out.mkdir()
        for sub in ('lift8','tmp','cache'):
            (out/sub).mkdir()
        shutil.copyfile(prior/'lift.npy',out/'lift.npy')
        (out/'protocol.json').write_text(json.dumps(dict(windows=windows,checkpoint=best,
            worker=sha(here/'dev_pair_worker.py'),split='val',mask='simulation_GT',combined=combined)))
        items=list(windows.items())
        with cf.ThreadPoolExecutor(2) as pool:
            list(pool.map(lane,[1,2],[items[::2],items[1::2]]))
        if brake:
            from validation_summary import summarize
            rows=list(csv.DictReader((data/'planned.csv').open()))
            report=summarize(out,rows,list(windows),modes=('lift8',))
            report['checkpoint_sha256']=best
            (out/'validation.json').write_text(json.dumps(report,allow_nan=False))
        print('finished',flush=True)
