import sys,os,subprocess as sp,json,shutil,fcntl,concurrent.futures as cf
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
out=root/sys.argv[1]
lock=open(root/'collect.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert (out/'00/pass.json').exists()
for src in ('lift36.py','lift_path.py'):
    assert (here/src).read_bytes()==(root/'code.UrQP2JkI'/src).read_bytes()
assert (out/'00/movie.npz').exists()
with (out/'launch.json').open('x') as f:json.dump(dict(pid=os.getpid(),code=str(here)),f)
def worker(gpu):
    for i in range(gpu,36,2):
        assert shutil.disk_usage(out).free>15*2**30
        assert not sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip()
        log=out/f'{i:02d}.log'
        print('start',gpu,i,flush=True)
        with log.open('xb') as f:
            rc=sp.run([sys.executable,'-B',here/'lift36.py',str(i),out,str(gpu)],stdout=f,stderr=sp.STDOUT,timeout=600,pass_fds=(lock.fileno(),)).returncode
        print('exit',gpu,i,rc,flush=True)
        case=out/f'{i:02d}'
        if rc:
            assert 'collect_depth_grasp_pilot.Rejected:' in log.read_text()
            if not (case/'movie.npz').exists():
                import numpy as np
                with np.load(case/'initial.npz') as m:
                    np.savez(case/'movie.npz',**{k:m[k][None] for k in ('head_rgb','wrist_rgb','phase','state','action')})
        else:assert (case/'pass.json').exists()
with cf.ThreadPoolExecutor(2) as pool:list(pool.map(worker,[1,2]))
assert len(list(out.glob('??/movie.npz')))==36
(out/'finished').touch()
sp.run([sys.executable,'-B',here/'grid36.py',out],check=True)
