"""Development only: repeat Duff lift origin correction on GPU1."""
from pathlib import Path
import hashlib, os, subprocess as sp, sys

root=Path.cwd()
src=root/'duff02.q6aWvRAm'
dst=Path(__file__).resolve().parent
assert __debug__ and dst.parent==root and dst.name.startswith('duo26.')
assert not any(k.startswith('DEV_') for k in os.environ)
assert hashlib.sha256((src/'duff.sha256').read_bytes()).hexdigest()=='17581ef93612d0ca3287f1c825a9f39ad7cd9a56c80bdec74c069aa87860511f'
sp.run(['sha256sum','--quiet','-c','duff.sha256'],cwd=src,check=True)
assert hashlib.sha256((root/'front400_v2/dev_controls/fixed_route02/results.json').read_bytes()).hexdigest()=='3d7ab616be40fdec1a587188fdbb997d0bdd575c432863444a5695ed699a76d4'
manifest=[]
for line in (src/'duff.sha256').read_text().splitlines():
    _,name=line.split()
    assert Path(name).name==name
    data=(src/name).read_bytes()
    if name=='next_plan.py':
        data=(root/'singleO.nl2a215w/next_plan.py').read_bytes()
        assert hashlib.sha256(data).hexdigest()=='a4453a77e2b1bf914cf62fcc66599be668f53ac84b002d1f997524d126cd4a08'
    if name in ('dev_pair_worker.py','duff_control.py','repair_fresh.py'):
        s=data.decode().replace('duff_origin02','duff_rep26')
        if name=='dev_pair_worker.py':
            s=s.replace("batch=batch.parent/'duff_rep26'","batch=root/'duff_rep26'")
        elif name=='repair_fresh.py':
            assert s.count('str(gpu)')==2
            s=s.replace('str(gpu)',"'1'")
        else:
            s=s.replace("target=base.parent/'duff_rep26'","target=root/'duff_rep26'")
            s=s.replace("fcntl.LOCK_EX|fcntl.LOCK_NB","fcntl.LOCK_EX")
            s=s.replace("dict(p,worker=", "dict(p,matched_plan=sha(source/'next_plan.py'),worker=")
            a=s.index("        with cf.ThreadPoolExecutor")
            b=s.index("        assert all([r",a)
            s=s[:a]+"        result={c:driver.lane(i) for i,c in enumerate(p['conditions'],1)}\n"+s[b:]
            s=s[:s.index("    assert not (root/'duff_rep26.log')")]+"""    p=driver.plan()
    assert json.loads((base/'protocol.json').read_bytes())==dict(p,matched_plan=sha(source/'next_plan.py'),worker=sha(source/'dev_pair_worker.py'),launcher=sha(source/'repair_fresh.py'))
    assert sha(base.parent/'duff_origin02/results.json')=='3a6eb059c9daaa2eed94af493aa5074364b0164ab9c74584095e052cfb7c9cf8'
    assert [j['id'] for j in p['rows'] if j['sku']=='DuffBeerCan']==ids
    if sys.argv[1]=='--check':
        print('verified',ids)
    else:
        assert sys.argv[1]=='--run'
        run()
"""
        compile(s,name,'exec')
        data=s.encode()
    file=dst/name
    if sys.argv[1]=='--check':
        with file.open('xb') as f:f.write(data)
    assert file.read_bytes()==data
    manifest.append(hashlib.sha256(data).hexdigest()+'  '+name+'\n')
m=dst/'duff.sha256'
if sys.argv[1]=='--check':
    with m.open('x') as f:f.writelines(manifest)
assert m.read_text()==''.join(manifest)
os.environ.update(DEV_MATCHED_BASE='1',DEV_FIXED_STATION='1',DEV_DUFF_ORIGIN='1',
    CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    PYTHONPATH='reference96/runs_96/visibleBandsCherrySodaCan96.NFP68eZl:reference96/recovery_full_shelf.Je35cnRJ',
    XDG_CACHE_HOME=str(root/'cache'),MS_ASSET_DIR=str(root/'reference96/sim_runtime_v01/ms_assets'),
    VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
os.execv(sys.executable,[sys.executable,'-B',str(dst/'duff_control.py'),sys.argv[1],hashlib.sha256(m.read_bytes()).hexdigest()])
