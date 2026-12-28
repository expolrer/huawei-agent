"""Isolated contact telemetry. No accepted samples or training outputs."""
import fcntl
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import subprocess

root = Path(__file__).resolve().parent.parent
source = root / 'code.oKehsEpM/demo88.py'
raw = source.read_bytes()
assert hashlib.sha256(raw).hexdigest() == '4cc5442af136d3e60845a5ff4386ba5c523f5e67a960e4b4d18c9b30528450bc'
marker = "                    self.contacts.add(('target_neighbor',x,y))"
assert raw.decode().count(marker) == 1
probe = """                    print('CONTACT', len(self.events), x,y, [(float(p.separation)*1000,float(np.linalg.norm(p.impulse))) for p in co.points],flush=True)
                    for n in (1,2):
                        a=products[pilot.row_actor_name(job,n)]
                        body=a._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                        print('POSE',n,refs[n-1],a.pose.sp.p,a.pose.sp.q,[(s.contact_offset,s.rest_offset) for s in body.collision_shapes],flush=True)
"""
script = compile(raw.decode().replace(marker,probe+marker),str(source),'exec')
if __name__ == '__main__':
    os.chdir(root)
    locks = [(root / x).open('r') for x in ('front400_v1/queue.lock','collect.lock')]
    for lock in locks:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    eid = int(sys.argv[1])
    gpu = {254:'2',259:'1'}[eid]
    assert not subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader']).strip()
    assert hashlib.sha256((root/'planned.csv').read_bytes()).hexdigest()=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    p = root/f'contact{eid}_probe01'
    p.mkdir()
    (p/'accepted').mkdir()
    (p/'planned.csv').write_bytes((root/'planned.csv').read_bytes())
    os.environ['TMPDIR']=str(p)
    tempfile.tempdir=str(p)
    sys.path.insert(0,str(source.parent))
    sys.argv=[str(source),str(eid),str(p),gpu,'accepted']
    exec(script,dict(__file__=str(source),__name__='__main__'))
