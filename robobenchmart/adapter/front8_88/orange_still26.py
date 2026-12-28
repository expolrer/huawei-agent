"""Counterfactual: same 86-step preparation, then hold the measured arm for 53 ticks."""
from pathlib import Path
import hashlib, json, os, shutil, sys, subprocess as sp, select, fcntl, time
import concurrent.futures as cf
import numpy as np

code=Path(__file__).resolve().parent
root=code.parent
data=root/'front400_v2'
src=root/'orange02.g6eUs9cN'
old=data/'dev_controls/orange_contact01'
out=root/'orange_still26'
worker=code/'dev_pair_worker.py'
assert __debug__ and Path.cwd()==root and not out.exists()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify():
    assert sha(src/'orange.sha256')=='496eb23b4b54e534843366f9cfc4364bb2c02e1d13b016acf29348abf0f7e39d'
    sp.run(['sha256sum','--quiet','-c','orange.sha256'],cwd=src,check=True)
    assert sha(old/'protocol.json')=='b0a7015bcb9bb24b3c30dfc75b19a392d4bbed461a2f1957a652953ecef115f3'
    assert sha(old/'results.json')=='1a402ff9396f701c17cecac81006c0ef73181c2474bdb768c44aaa98e4a9b174'
    assert sha(src/'dev_pair_worker.py')=='0f867371f3c6cf0ecc2a360787e7c80d188de60076b2de1e1341e01da5e2a97a'
    assert sha(plan)=='a4453a77e2b1bf914cf62fcc66599be668f53ac84b002d1f997524d126cd4a08'
    assert sha(data/'train_dwell01/best.pt')==config['checkpoint']
    for c in config['conditions']:
        assert sha(old/c/'lift.npy')==config['lift']
        for r in results[c]:
            for k,v in r['hashes'].items():
                assert sha(old/c/'lift8'/format(r['id'],'03')/k)==v

def freeze():
    for line in (src/'orange.sha256').read_text().splitlines():
        _,n=line.split()
        assert Path(n).name==n
        shutil.copyfile(src/n,code/n)
    shutil.copyfile(plan,code/'next_plan.py')
    s=worker.read_text()
    def swap(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    swap("batch=batch.parent/'orange_contact01'","batch=root/'orange_still26'")
    swap("        # Match demo88.play at frame 86, after the guarded preparation.", """
        assert orange and fixed_station and mode=='lift8' and cap.strict_preparation
        previous=dataset/'dev_controls/orange_contact01'/cohort/mode/work.name
        for file in ('station.json','alignment.json','start.json'):
            assert sha(previous/file)==sha(work/file)
        with np.load(previous/'post_step.npz') as z:
            np.testing.assert_array_equal(z['after'][:86],np.stack(post))
        ticks=list(map(json.loads,(previous/'substeps.jsonl').read_text().splitlines()))
        assert len(substeps)==430 and int(b.sim_freq)==100
        np.testing.assert_array_equal([t['poses'] for t in ticks[:430]],[t['poses'] for t in substeps])
        stop=c.arm_state(b,cap.joint_names).copy()
        jaw=float(np.clip((stop[7]-.02)/.03,-1.,1.))
        (work/'matched.json').write_text(json.dumps(dict(steps=86,hold=stop.tolist(),seed=job['seed'])))
        guard(np.tile(stop[:7],(53,1)))
        for _ in range(53):
            cap.tick(stop[:7],jaw)
        return dict(case=key,info=dict(diagnostic=True,id=eid,steps=len(cap.events)))
""")
    swap("if prep_control or mode.startswith('probe')", "if orange or prep_control or mode.startswith('probe')")
    compile(s,str(worker),'exec')
    worker.write_text(s)
    with (code/'manifest').open('x') as f:
        for p in sorted(code.glob('*.py')):
            print(sha(p),p.name,sep='  ',file=f)
    print(sha(code/'manifest'))

def lane(gpu):
    c=config['conditions'][gpu-1]
    dest=out/c
    for name in ('lift8','tmp','cache'):
        (dest/name).mkdir(parents=True)
    shutil.copyfile(old/c/'lift.npy',dest/'lift.npy')
    env=dict(os.environ,DEV_MATCHED_BASE='1',DEV_FIXED_STATION='1',DEV_ORANGE_CONTACT='1',
        DEV_FRESH_PAIR='1',DEV_TRAIN_DWELL_SHA=config['checkpoint'],DEV_DWELL='8',DEV_RESUME_CHUNKS='1',
        TMPDIR=str(dest/'tmp'),XDG_CACHE_HOME=str(dest/'cache'),CUDA_CACHE_PATH=str(dest/'cache'),
        DEV_RGBD='1',DEV_EARLY='1',DEV_POST_STATE='1',DEV_SETTLE='1',DEV_WIDE=str(gpu-1),
        DEV_BRAKE='1',DEV_TERMINAL='1',DEV_COMBINED='1',DEV_RETIME='0',DEV_LATCH='0',
        CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        PYTHONPATH='reference96/runs_96/visibleBandsCherrySodaCan96.NFP68eZl:reference96/recovery_full_shelf.Je35cnRJ',
        MS_ASSET_DIR=str(root/'reference96/sim_runtime_v01/ms_assets'),VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    records=[]
    for i in config['run_ids']:
        assert not sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip()
        folder=dest/'lift8'/format(i,'03')
        with (dest/f'{i:03}.log').open('xb') as f:
            sp.run([sys.executable,'-B',worker,str(i),data,str(gpu),'lift8',c],env=env,stdout=f,
                   stderr=sp.STDOUT,timeout=900,check=True,pass_fds=(lock.fileno(),))
        result=json.loads((folder/'result.json').read_bytes())
        assert result['id']==i and (folder/'matched.json').exists()
        if result.get('diagnostic'):
            assert result['steps']==139
        else:
            assert result['passed'] is False
        records.append(dict(result=result,substeps=sha(folder/'substeps.jsonl')))
        print(c,result,flush=True)
    return records

config=json.loads((old/'protocol.json').read_bytes())
results=json.loads((old/'results.json').read_bytes())
plan=root/'resume26.MgMcLl1E/next_plan.py'
verify()
if sys.argv[1]=='freeze':
    freeze()
    sys.exit()

def preflight():
    assert sha(code/'manifest')==sys.argv[2]
    sp.run(['sha256sum','--quiet','-c','manifest'],cwd=code,check=True)
    from next_plan import paired_rows
    assert config['rows']==paired_rows(data)
    assert config['run_ids']==list(range(22,180,36))
    assert config['conditions']==['transfer_nominal','transfer_double']
    assert config['control']==sha(code/'orange_control.py')
    assert not any(k.startswith('DEV_') for k in os.environ)
    print('verified',flush=True)

preflight()
if sys.argv[1]=='check':
    sys.exit()
assert sys.argv[1]=='run'
fd=os.pidfd_open(2653179)
proc=Path('/proc/2653179')
assert (proc/'cwd').resolve()==root and (proc/'fd/1').resolve()==root/'uniform36a.log'
assert b'uniform26.PKgPZfAa/uniform_queue.py' in (proc/'cmdline').read_bytes()
print('waiting for uniform36a',flush=True)
assert select.select([fd],[],[],15*3600)[0]
os.close(fd)
with (root/'collect.lock').open('a') as lock:
    end=time.monotonic()+7200
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic()>=end:raise TimeoutError('collect.lock')
            time.sleep(5)
    verify()
    preflight()
    assert shutil.disk_usage(root).free>25*2**30
    out.mkdir()
    config.update(worker=sha(worker),matched_plan=sha(code/'next_plan.py'),diagnostic_only=True,
                  source=sha(old/'protocol.json'),manifest=sys.argv[2])
    (out/'protocol.json').write_text(json.dumps(config))
    with cf.ThreadPoolExecutor(2) as pool:
        summary=dict(zip(config['conditions'],pool.map(lane,[1,2])))
    (out/'results.json').write_text(json.dumps(summary))
    print('finished',sha(out/'results.json'))
