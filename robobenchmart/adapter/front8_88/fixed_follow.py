"""Gate development comparisons on the isolated 024 lift experiment."""
import importlib.util
import os
import fcntl
import subprocess as sp
import sys
from pathlib import Path
import hashlib
import json

code=Path(__file__).resolve().parent
root=code.parent
prep=code
controls=root/'front400_v2/dev_controls'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    if not __debug__ or Path.cwd()!=root or 'PYTHONOPTIMIZE' in os.environ:
        raise RuntimeError('unexpected environment')
    assert os.environ['DEV_FIXED_STATION']==os.environ['DEV_MATCHED_BASE']=='1'
    assert 'DEV_MATCHED_ROUTE' not in os.environ and 'DEV_PREP_CONTROL' not in os.environ
    assert not (controls/'matched_route01').exists()
    assert digest(code/'fixed.sha256')==sys.argv[2]
    sp.run(['sha256sum','--quiet','-c','fixed.sha256'],cwd=code,check=True)


def diagnostic():
    spec=importlib.util.spec_from_file_location('diag',prep/'prep024.py')
    diag=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diag)
    plan,h=diag.inputs()
    original=diag.metrics(diag.dirs[1])
    assert original[diag.conditions[0]]['max_rad']>1e-5
    return diag,plan,h


def gate():
    verify()
    diag,plan,h=diagnostic()
    assert 'Traceback' not in (root/'fixed_follow02.log').read_text()
    for i,tag in enumerate(('prep024_fixed02','prep024_repeat02')):
        out=controls/tag
        dest=out/diag.conditions[1]/'lift8/024'
        p=json.loads((out/'protocol.json').read_bytes())
        assert p==dict(plan,worker=digest(diag.worker),matched_plan=digest(code/'next_plan.py'),
                       original_lift=h[1],control_lift=h[i],diagnostic_only=True)
        assert digest(dest/'variation.json')==digest(diag.dirs[1]/'variation.json')
        assert json.loads((dest/'result.json').read_bytes())==dict(diagnostic=True,frame=86,id=24,seed=2026150024)
        st=json.loads((dest/'station.json').read_bytes())
        assert st['job']==plan['rows'][24] and st['lock']['lift_reference_m']==h[i]
        measures=diag.metrics(dest)
        assert measures==json.loads((out/'comparison.json').read_bytes())
        m=measures[diag.conditions[i]]
        assert m['lift_delta_m']==0 and m['max_rad']<=(0 if i else 1e-5)
    from paired_station import references
    assert len(references(diag.base,plan['rows']))==180


def stage(label):
    gate()
    name='fixed_'+label+'01'
    log=root/(name+'.log')
    assert not (controls/name).exists()
    env=dict(os.environ,DEV_MATCHED_ROUTE=str(int(label=='route')))
    with log.open('xb') as f:
        sp.run([sys.executable,'-Bu',code/'repair_fresh.py','--run'],env=env,
               stdout=f,stderr=sp.STDOUT,check=True)
    results=controls/name/'results.json'
    key=digest(results)
    assert log.read_text().splitlines()[-1]=='finished '+key
    rows=json.loads(results.read_bytes())
    assert set(rows)=={'transfer_nominal','transfer_double'}
    for records in rows.values():
        assert [r['seed'] for r in records]==list(range(2026150000,2026150180))
    verify()
    sp.run([sys.executable,'-B',code/'audit_offset_pairs.py','--fixed-'+label],
           env=dict(env,CUDA_VISIBLE_DEVICES=''),check=True,timeout=1800)
    assert digest(results)==key
    print('verified',name,key,flush=True)


if __name__=='__main__':
    verify()
    diag,plan,h=diagnostic()
    for name in ('fixed_base01','fixed_route01','prep024_repeat02','prep024_fixed02'):
        assert not (controls/name).exists() and not (root/(name+'.log')).exists()
    failed=controls/'prep024_repeat'
    assert digest(failed/'protocol.json')=='bdad3bd52f8cf4cab98000dd9a7bf6af379eee8f68a40319a91a232022749be9'
    assert not any((failed/'transfer_double/lift8').iterdir())
    assert 'Not equal to tolerance' in (root/'matched_follow01.log').read_text()
    assert digest(diag.base/'results.json')=='66268c61202ee977385457b59b83bb8d508b3328e9f6c27e8374802acb55aa4b'
    from repair_fresh import plan as fixed_plan
    assert fixed_plan()['rows']==plan['rows']
    if sys.argv[1]=='--check':
        print('diagnostic source and queue verified')
        sys.exit()
    assert sys.argv[1]=='--follow'
    with (root/'collect.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        del os.environ['DEV_FIXED_STATION']
        repeat=diag.run('prep024_repeat02',h[1],lock)
        assert repeat[diag.conditions[1]]['max_rad']==0
        fixed=diag.run('prep024_fixed02',h[0],lock)
        assert fixed[diag.conditions[0]]['max_rad']<=1e-5
        os.environ['DEV_FIXED_STATION']='1'
    stage('base')
    stage('route')
