"""Validation only: change lift timing without changing its endpoint or the controller."""
import concurrent.futures as cf
import csv, fcntl, hashlib, json, os, shutil, subprocess as sp, sys
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
data=root/'front400_v2'
old=data/'dev_lift01'
out=data/'dev_retime02'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def plan():
    assert sha(data/'train/best.pt')=='b3fbf7f593989bd2e4292422c7b2c105d96ee07f4de5f6639ef66c610851fee7'
    assert sha(data/'gate.json')=='61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033'
    assert sha(data/'planned.csv')=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    assert sha(old/'lift.npy')=='316b403be7fc94e19aafe240fc3ca72b1b83beca75672997b040e228f4ea1d77'
    rows=list(csv.DictReader((data/'planned.csv').open()))
    ids=list(range(40,400,50))
    assert len({rows[i]['sku'] for i in ids if rows[i]['split']=='val'})==8
    a=np.load(old/'lift.npy')
    t=[2,2.9,3.75,4.6,5.45,6.3,7.15,8]
    u=np.stack([np.interp(t,np.arange(1,9),v) for v in a[:8].T],axis=1)
    np.testing.assert_array_equal(u[[0,7]],a[[1,7]])
    vel=np.diff(np.vstack([np.zeros((2,7)),u]),axis=0)*20
    assert abs(vel).max()<=.9 and abs(np.diff(vel,axis=0)).max()<=.125
    print(ids,abs(vel).max(),abs(np.diff(vel,axis=0)).max(),flush=True)
    return ids,u

def lane(gpu,ids):
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',DEV_DWELL='8',DEV_RESUME_CHUNKS='1',DEV_RETIME='1',
             DEV_RETIME_SHA=sha(out/'lift.npy'),TMPDIR=str(out/'tmp'),XDG_CACHE_HOME=str(out/'cache'))
    env.pop('DEV_TRAIN_DWELL_SHA',None)
    for i in ids:
        assert shutil.disk_usage(out).free>55*2**30
        assert not sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip()
        with (out/f'{i:03}.log').open('xb') as log:
            sp.run([sys.executable,'-B',here/'dev_pair_worker.py',str(i),data,str(gpu),'lift8'],
                   env=env,stdout=log,stderr=sp.STDOUT,check=True,timeout=900,pass_fds=(lock.fileno(),))
        sub=Path('lift8')/f'{i:03}'
        assert sha(out/sub/'station.json')==sha(old/sub/'station.json')
        with np.load(out/sub/'movie.npz') as new,np.load(old/sub/'movie.npz') as prior:
            start=np.flatnonzero(np.convolve(prior['held'].astype(int),np.ones(6),'valid')==6)[0]+14
            for key in ('state','action','held'):
                np.testing.assert_array_equal(new[key][:start],prior[key][:start])
        print(i,start,json.loads((out/sub/'result.json').read_bytes()),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        plan()
    else:
        assert sys.argv[1:]==['--run']
        lock=open(root/'collect.lock','a')
        fcntl.flock(lock,fcntl.LOCK_EX)
        ids,u=plan()
        out.mkdir()
        for sub in ('lift8','tmp','cache'):
            (out/sub).mkdir()
        np.save(out/'lift.npy',u)
        with cf.ThreadPoolExecutor(2) as pool:
            list(pool.map(lane,[1,2],[ids[::2],ids[1::2]]))
        print('finished',flush=True)
