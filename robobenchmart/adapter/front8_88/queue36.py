import os,sys,json,subprocess as sp,shutil,fcntl,concurrent.futures as cf
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
out=root/sys.argv[1]
lock=open(root/'collect.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not out.exists()
out.mkdir()
(out/'launch.json').write_text(json.dumps(dict(pid=os.getpid(),code=str(here))))
def worker(gpu):
    for i in range(gpu-1,36,2):
        if shutil.disk_usage(out).free<15*2**30:raise RuntimeError('disk low')
        if sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip():
            raise RuntimeError('GPU busy '+str(gpu))
        print('start',gpu,i,flush=True)
        with open(out/f'{i:02d}.log','xb') as f:
            rc=sp.run([sys.executable,'-B',here/'verify36.py',str(i),out,str(gpu)],stdout=f,stderr=sp.STDOUT,timeout=600,pass_fds=(lock.fileno(),)).returncode
        print('exit',gpu,i,rc,flush=True)
        if rc and not (out/f'{i:02d}/movie.npz').exists():
            raise RuntimeError('inspect '+str(i))
with cf.ThreadPoolExecutor(2) as pool:
    list(pool.map(worker,[1,2]))
(out/'finished').touch()
