"""Requeue only the two idle Dex waiters after GPU2 moved to PPO."""
import hashlib, os, signal, select, subprocess as sp, sys, tempfile
from pathlib import Path

root = Path.cwd()
assert __debug__ and root == Path('/work/operator/workspace/dexgraspvla_front8_v01')
py = 'reference96/sim_runtime_v01/venv/bin/python'
src = root/'uniform26.PKgPZfAa'
other = root/'orangeStill.eE4Jv4nS'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def waiting(pid, parent, script, log):
    fd = os.pidfd_open(pid)
    proc = Path('/proc')/str(pid)
    assert (proc/'cwd').resolve()==root and (proc/'fd/1').resolve()==root/log
    assert script.encode() in (proc/'cmdline').read_bytes().split(b'\0')
    assert (proc/'wchan').read_text().strip()=='do_select'
    assert 'Pid:\t'+str(parent)+'\n' in (proc/'fdinfo/3').read_text()
    return fd

def check():
    assert (Path('/proc/2639849/fd/1')).resolve()==root/'fixed_route02.log'
    assert not (root/'uniform36a').exists() and not (root/'orange_still26').exists()
    return [waiting(2672519,2653179,'orangeStill.eE4Jv4nS/orange_still26.py','orange_still26.log'),
            waiting(2653179,2639849,'uniform26.PKgPZfAa/uniform_queue.py','uniform36a.log')]

check()
assert digest(src/'uniform_queue.py')=='468aeaf929736f122a3bf3238443ba6050e382c2b62e15478ccc1598ecf45558'
assert digest(src/'uniform36.py')=='d4c1e9f7934366d9620620ab502ffd5a81d8d7e493ade808be7a89bb39be207f'
assert digest(other/'manifest')=='eb337e18b5cc5432d326386adc63a6a6c451f9c0576abcb15f3f2774a76c1b3e'
sp.run(['sha256sum','--quiet','-c','manifest'],cwd=other,check=True)
u=Path(tempfile.mkdtemp(dir=root,prefix='singleU.'))
o=Path(tempfile.mkdtemp(dir=root,prefix='singleO.'))
import shutil
shutil.copyfile(src/'uniform36.py',u/'uniform36.py')
def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

s=change((src/'uniform_queue.py').read_text(),'    with cf.ThreadPoolExecutor(2) as pool:\n        list(pool.map(lane,[1,2]))','    for i in range(1,36):\n        one(i,1)')
(u/'uniform_queue.py').write_text(s)
args=[py,'-Bu',str(u.relative_to(root)/'uniform_queue.py'),'check',digest(u/'uniform_queue.py'),digest(u/'uniform36.py')]
sp.run(args,check=True)
s=change((other/'orange_still26.py').read_text(),'def lane(gpu):',"def lane(index):\n    gpu=1")
s=s.replace('gpu-1','index-1')
s=change(s,'with cf.ThreadPoolExecutor(2) as pool:', 'with cf.ThreadPoolExecutor(1) as pool:')
s=s.replace('2653179',"{pid}").replace("Path('/proc/{pid}')","Path(f'/proc/{pid}')").replace('os.pidfd_open({pid})','os.pidfd_open(pid)')
s=change(s,"fd=os.pidfd_open(pid)","pid=int(sys.argv[3])\nfd=os.pidfd_open(pid)")
s=change(s,'uniform36a.log','uniform36a_single.log')
s=change(s,src.name,u.name)
(o/'orange_still26.py').write_text(s)
orange=[py,'-Bu',str(o.relative_to(root)/'orange_still26.py'),'freeze']
sp.run(orange,check=True)
orange[3:]=['check',digest(o/'manifest')]
sp.run(orange,check=True)
assert digest(o/'dev_pair_worker.py')==digest(other/'dev_pair_worker.py')
print(args,orange,flush=True)
if sys.argv[1]=='run':
    with open('uniform36a_single.log','xb') as f, open('orange_still26_single.log','xb') as g:
        for fd in check():
            signal.pidfd_send_signal(fd,signal.SIGTERM)
            assert select.select([fd],[],[],10)[0]
        args[3]=orange[3]='run'
        def launch(cmd,log):
            return sp.Popen(cmd,stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,start_new_session=True).pid
        first=launch(args,f)
        print(first,launch(orange+[str(first)],g))
