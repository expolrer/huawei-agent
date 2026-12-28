"""Finish fixed_route02 on GPU1, keeping the original worker and both offset scales."""
from pathlib import Path
import fcntl, hashlib, json, os, select, shutil, subprocess as sp, sys, time
import numpy as np

root = Path.cwd()
code = root/'resume26.MgMcLl1E'
assert __debug__ and root == Path('/work/operator/workspace/dexgraspvla_front8_v01')
assert not any(k.startswith('DEV_') for k in os.environ)
os.environ.update(DEV_MATCHED_BASE='1', DEV_FIXED_STATION='1', DEV_MATCHED_ROUTE='1',
    CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    PYTHONPATH='reference96/runs_96/visibleBandsCherrySodaCan96.NFP68eZl:reference96/recovery_full_shelf.Je35cnRJ',
    XDG_CACHE_HOME=str(root/'cache'), MS_ASSET_DIR=str(root/'reference96/sim_runtime_v01/ms_assets'),
    VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
sys.path.insert(0,str(code))
sys.path.extend(os.environ['PYTHONPATH'].split(':'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    assert sha(code/'resume.sha256')=='a7d428bbb34318c01d3e5bac3d2f88ac57d1767012709a9801cf44026f481bc9'
    sp.run(['sha256sum','--quiet','-c','resume.sha256'],cwd=code,check=True)
    assert sha(Path(__file__))==sys.argv[2]


verify()
import repair_fresh as d
from matched_route import compare
from paired_station import verify_readback
from resume_route26 import check, base, out
check()
assert d.out==out and d.worker==code/'dev_pair_worker.py'
assert sha(out/'protocol.json')=='578b157c53798b8c2be1e3117ea1b8b71a8ff848aeb1f2715fcebe9dd93be063'
assert sha(out/'resume.json')=='59334c0ee7d209fa3262074f2e1fe3b1966a0ae1f7802be0d1b8862ba017754e'
p = d.plan()
p['baseline_results']=sha(base/'results.json')
assert p==json.loads((out/'protocol.json').read_bytes())
prior=json.loads((base/'results.json').read_bytes())
assert p['conditions']==['transfer_nominal','transfer_double']
assert [j['id'] for j in p['rows']]==list(range(180))
assert [j['seed'] for j in p['rows']]==list(range(2026150000,2026150180))


def inspect(c, scale, j):
    i=j['id']
    folder=out/c/'lift8'/f'{i:03}'
    r=d.review(folder,j)
    verify_readback(folder,p['station_refs'],j)
    r['identical_steps']=compare(base/c/'lift8'/folder.name,folder,j,prior[c][i])
    f=folder/'mask_audit.jsonl'
    masks=list(map(json.loads,f.read_text().splitlines())) if f.exists() else []
    assert masks or not r['handoff']
    r.update(mask_steps=len(masks),mask_misses=sum(x['hit']==0 for x in masks))
    d.offset_review(folder,j,scale,r)
    assert r['seed']==j['seed']
    return r


def prefix(c,n):
    dest=out/c
    assert sha(dest/'lift.npy')==sha(d.src/c/'lift.npy')
    np.testing.assert_array_equal(np.load(dest/'retreat.npy'),d.retreat_profile())
    assert sorted(x.name for x in (dest/'lift8').iterdir())==[f'{i:03}' for i in range(n)]
    assert sorted(x.name for x in dest.glob('*.log'))==[f'{i:03}.log' for i in range(n)]
    assert all((dest/'lift8'/f'{i:03}'/'result.json').is_file() for i in range(n))


def worker(j,lock):
    c='transfer_double'
    dest=out/c
    i=j['id']
    assert 90<=i<180 and not (dest/'lift8'/f'{i:03}').exists()
    assert not sp.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader']).strip()
    assert shutil.disk_usage(root).free>25*2**30
    on=str(int(j['sku']=='FantaSaborNaranja2L'))
    env=dict(os.environ, DEV_FRESH_PAIR='1',DEV_TRAIN_DWELL_SHA=p['checkpoint'],DEV_DWELL='8',
        DEV_RESUME_CHUNKS='1',TMPDIR=str(dest/'tmp'),XDG_CACHE_HOME=str(dest/'cache'),
        CUDA_CACHE_PATH=str(dest/'cache'),DEV_RGBD='1',DEV_EARLY='1',DEV_POST_STATE='1',
        DEV_SETTLE='1',DEV_WIDE='1',DEV_BRAKE='1',DEV_TERMINAL='1',DEV_COMBINED='1',
        DEV_LATCH='0',DEV_RETIME='0',DEV_LIME_SEAT=str(int(j['sku']=='SparklingLime')),
        DEV_FANTA_PREFIX=on,DEV_LATERAL=on,DEV_LAT_FULL=on,DEV_LAT_EXTEND=on,DEV_RETREAT=on)
    with (dest/f'{i:03}.log').open('xb') as log:
        sp.run([sys.executable,'-B',d.worker,str(i),d.data,'1','lift8',c],env=env,stdout=log,
               stderr=sp.STDOUT,check=True,timeout=900,pass_fds=(lock.fileno(),))


prefix('transfer_double',90)
for scale,c in enumerate(p['conditions'],1):
    print(c,inspect(c,scale,p['rows'][89])['handoff'],flush=True)
if sys.argv[1]=='check':
    sys.exit()
assert sys.argv[1]=='run'
fd=os.pidfd_open(2711811)
proc=Path('/proc/2711811')
assert (proc/'cwd').resolve()==root and (proc/'fd/1').resolve()==root/'orange_still26_single.log'
assert b'singleO.nl2a215w/orange_still26.py' in (proc/'cmdline').read_bytes().split(b'\0')
print('waiting for orange_still26_single',flush=True)
assert select.select([fd],[],[],18*3600)[0]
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
    assert not any(Path('/proc',str(x)).exists() for x in (2639849,2711810))
    assert not (out/'results.json').exists()
    assert p==json.loads((out/'protocol.json').read_bytes())
    assert sha(base/'results.json')==p['baseline_results']
    assert 'AssertionError' in (root/'fixed_route02.log').read_text().splitlines()[-1]
    records={}
    for scale,c in enumerate(p['conditions'],1):
        n=180 if scale==1 else 90
        prefix(c,n)
        records[c]=[inspect(c,scale,j) for j in p['rows'][:n]]
    with (out/'tail_gpu1.json').open('x') as f:
        json.dump(dict(source=sys.argv[2],previous=sha(root/'fixed_route02.log'),first=90,scale=2,gpu=1),f)
    for j in p['rows'][90:]:
        worker(j,lock)
        r=inspect('transfer_double',2,j)
        records['transfer_double'].append(r)
        print(j['id'],r['handoff'],r['reason'],flush=True)
    assert all([x['seed'] for x in rows]==list(range(2026150000,2026150180)) for rows in records.values())
    with (out/'results.json').open('x') as f:
        json.dump(records,f,allow_nan=False)
    digest=sha(out/'results.json')
    sp.run([sys.executable,'-B',code/'audit_offset_pairs.py','--fixed-route'],
           env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True,timeout=1800)
    assert sha(out/'results.json')==digest
    print('finished',digest,flush=True)
