"""Isolated 36-case fixed-bottom replay after the active development queue."""
import concurrent.futures as cf
import fcntl, hashlib, json, os, select, shutil, subprocess as sp, sys, time
from pathlib import Path
import numpy as np

code=Path(__file__).resolve().parent
root=code.parent
prior=root/'code.gFIAMjOb'
out=root/'uniform36a'
assert __debug__ and root==Path.cwd() and not out.exists()
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify():
    assert sha(prior/'code.sha256')=='0d42727a1139df7046dd51906261dfb36d7b5fa7127ef36c2aa161272a70882a'
    for line in (prior/'code.sha256').read_text().splitlines():
        h,name=line.split()
        assert Path(name).name==name and sha(prior/name)==h
        if not (code/name).exists():
            shutil.copyfile(prior/name,code/name)
        assert sha(code/name)==h
    assert [sha(code/n) for n in ('uniform_queue.py','uniform36.py')]==sys.argv[2:]
    compile((code/'uniform36.py').read_text(),'uniform36.py','exec')

def one(i,gpu):
    assert shutil.disk_usage(out).free>25*2**30
    assert not sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip()
    log=out/f'{i:02}.log'
    folder=out/f'{i:02}'
    with log.open('xb') as f:
        rc=sp.run([sys.executable,'-B',code/'uniform36.py',str(i),out,str(gpu)],
                  stdout=f,stderr=sp.STDOUT,pass_fds=(lock.fileno(),),timeout=900).returncode
    if rc:
        assert 'collect_depth_grasp_pilot.Rejected:' in log.read_text() and not (folder/'pass.json').exists()
    else:
        assert (folder/'pass.json').is_file()
        with np.load(folder/'relative.npz') as r,np.load(folder/'movie.npz') as m:
            np.testing.assert_array_equal(r['frame'],np.arange(266))
            np.testing.assert_array_equal(r['command'],m['action'])
            np.testing.assert_allclose(r['q'][:,4:11],m['state'][:,:7],atol=1e-6,rtol=0)
            assert r['attached'][209:].all() and not r['attached'][:209].any()
            assert m['held'][-6:].all() and np.isfinite(r['links']).all()
    print(i,rc,flush=True)
    return rc

def lane(gpu):
    for i in range(gpu,36,2):
        one(i,gpu)

verify()
if sys.argv[1]=='check':
    sys.exit()
assert sys.argv[1]=='run'
proc=Path('/proc/2639849')
fd=os.pidfd_open(2639849)
assert (proc/'cwd').resolve()==root and (proc/'fd/1').resolve()==root/'fixed_route02.log'
assert b'resume26.MgMcLl1E/resume_route26.py' in (proc/'cmdline').read_bytes()
print('waiting for fixed_route02',flush=True)
assert select.select([fd],[],[],12*3600)[0]
os.close(fd)
with (root/'collect.lock').open('a') as lock:
    deadline=time.monotonic()+7200
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic()>deadline:
                raise TimeoutError('collect.lock')
            time.sleep(5)
    verify()
    out.mkdir()
    (out/'launch.json').write_text(json.dumps(dict(pid=os.getpid(),code=str(code),sha=sys.argv[2:])))
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        PYTHONPATH='reference96/runs_96/visibleBandsCherrySodaCan96.NFP68eZl:reference96/recovery_full_shelf.Je35cnRJ',
        XDG_CACHE_HOME=str(out/'cache'),MS_ASSET_DIR=str(root/'reference96/sim_runtime_v01/ms_assets'),
        VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    assert one(0,1)==0
    with cf.ThreadPoolExecutor(2) as pool:
        list(pool.map(lane,[1,2]))
    (out/'finished').touch(exist_ok=False)
