"""Counterfactual only: replay every validation rollout with post-binding opening."""
import concurrent.futures as cf
import csv, fcntl, json, os, shutil, subprocess as sp, sys
from pathlib import Path
import numpy as np
from dev_terminal import here, root, data, prior, best, sha

out=data/'dev_latch02'


def plan(partial):
    assert sha(data/'train_dwell01/best.pt')==best
    assert sha(data/'gate.json')=='61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033'
    assert sha(data/'planned.csv')=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    assert sha(prior/'lift.npy')=='316b403be7fc94e19aafe240fc3ca72b1b83beca75672997b040e228f4ea1d77'
    rows=list(csv.DictReader((data/'planned.csv').open()))
    ids=[i for i,r in enumerate(rows) if r['split']=='val']
    assert len(ids)==40
    if not partial:
        summary=json.loads((prior/'validation.json').read_bytes())
        assert summary['checkpoint_sha256']==best and len(summary['trials'])==80
        hashes={(r['mode'],r['id']):r['sha256'] for r in summary['trials']}
    windows={}
    for i in ids:
        for mode in ('c16','lift8'):
            sub=f'{mode}/{i:03}'
            folder=prior/sub
            if partial and not (folder/'result.json').exists():
                continue
            if not partial:
                assert sha(folder/'result.json')==hashes[mode,i]
            assert sha(folder/'station.json')==sha(data/'accepted'/folder.name/'station.json')
            with np.load(folder/'movie.npz') as z:
                positive=np.flatnonzero((z['phase']==2)&(z['action'][:,7]>=0))
                if not len(positive):
                    continue
                frame=int(positive[0])
                assert frame>=100 and z['held'][frame-6:frame].all()
                trace=json.loads((folder/'trace.jsonl').read_text().splitlines()[frame-94])
                assert trace['attached'] and trace['held']>=6
                assert np.float32(trace['raw'][7])==z['action'][frame,7]
                windows[sub]=frame
    assert windows['lift8/291']==275
    return windows


def lane(gpu,items):
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',DEV_LATCH='1',DEV_DWELL='8',DEV_TRAIN_DWELL_SHA=best,
             DEV_RESUME_CHUNKS='1',TMPDIR=str(out/'tmp'),XDG_CACHE_HOME=str(out/'cache'),
             CUDA_CACHE_PATH=str(out/'cache'))
    for sub,t in items:
        mode,idx=sub.split('/')
        assert shutil.disk_usage(out).free>55*2**30
        assert not sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip()
        with (out/f'{mode}-{idx}.log').open('xb') as log:
            sp.run([sys.executable,'-B',here/'dev_pair_worker.py',idx,data,str(gpu),mode],
                   env=env,stdout=log,stderr=sp.STDOUT,check=True,timeout=900,pass_fds=(lock.fileno(),))
        assert sha(out/sub/'station.json')==sha(prior/sub/'station.json')
        with np.load(out/sub/'movie.npz') as new,np.load(prior/sub/'movie.npz') as old:
            for key in ('state','action','held','clearance'):
                np.testing.assert_array_equal(new[key][:t],old[key][:t])
            np.testing.assert_array_equal(new['state'][t],old['state'][t])
            np.testing.assert_array_equal(new['action'][t,:7],old['action'][t,:7])
            assert new['action'][t,7]==-1 and (new['action'][t:,7]<0).all()
            print(sub,t,bool(new['held'][t]),json.loads((out/sub/'result.json').read_bytes()),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        print(plan(True))
    else:
        assert sys.argv[1:]==['--run']
        lock=open(root/'collect.lock','a')
        fcntl.flock(lock,fcntl.LOCK_EX)
        windows=plan(False)
        out.mkdir()
        for sub in ('lift8','c16','tmp','cache'):
            (out/sub).mkdir()
        shutil.copyfile(prior/'lift.npy',out/'lift.npy')
        (out/'protocol.json').write_text(json.dumps(dict(windows=windows,checkpoint=best,
            worker=sha(here/'dev_pair_worker.py'),split='val',mask='simulation_GT')))
        items=list(windows.items())
        with cf.ThreadPoolExecutor(2) as pool:
            list(pool.map(lane,[1,2],[items[::2],items[1::2]]))
        print('finished',flush=True)
