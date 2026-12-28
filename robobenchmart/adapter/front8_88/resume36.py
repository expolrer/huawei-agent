from pathlib import Path
import json,fcntl,os,shutil,subprocess as sp,sys,concurrent.futures as cf
here=Path(__file__).resolve().parent
root=here.parent
old=root/'review36b'
out=root/'review36c'
out.mkdir()
(out/'launch.json').write_text(json.dumps(dict(pid=os.getpid(),code=str(here))))
lock=open(root/'collect.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX)
import time
for _ in range(15):
    if not Path('/proc/89545').exists():break
    time.sleep(1)
assert not Path('/proc/89545').exists()
assert not (old/'finished').exists()
def run(gpu):
    for i in range(gpu-1,36,2):
        name=f'{i:02d}'
        src=old/name
        if src.exists():
            if (src/'movie.npz').exists():
                assert (src/'pass.json').exists() or 'collect_depth_grasp_pilot.Rejected:' in (old/(name+'.log')).read_text()
                (out/name).symlink_to(src,target_is_directory=True)
                continue
            assert 'collect_depth_grasp_pilot.Rejected:' in (old/(name+'.log')).read_text()
            print('recover rejected frame only',name,flush=True)
        assert shutil.disk_usage(out).free>15*2**30
        assert not sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip()
        log=out/(name+'.log')
        print('start',gpu,i,flush=True)
        with log.open('xb') as f:
            rc=sp.run([sys.executable,'-B',here/'verify36.py',str(i),out,str(gpu)],stdout=f,stderr=sp.STDOUT,timeout=600,pass_fds=(lock.fileno(),)).returncode
        print('exit',gpu,i,rc,flush=True)
        assert (out/name/'movie.npz').exists()
        if rc:assert 'collect_depth_grasp_pilot.Rejected:' in log.read_text()
        if src.exists():
            old_reason=(old/(name+'.log')).read_text().split('collect_depth_grasp_pilot.Rejected:')[-1].strip()
            assert rc and old_reason in log.read_text()
with cf.ThreadPoolExecutor(2) as pool:
    list(pool.map(run,[1,2]))
assert len({p.resolve() for p in out.glob('??/movie.npz')})==36
(out/'finished').touch()
sp.run([sys.executable,'-B',here/'grid36.py',out],check=True)
