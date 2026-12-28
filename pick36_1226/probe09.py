"""Restart-isolated, no arm commands: diagnose the two full-shelf reset protocols."""
from pathlib import Path
import fcntl
import sys
import time
import numpy as np
import paired06 as base

c = base.c
out = base.here/'probe09_dev'
worker = base.here/'probe09_worker.py'


def run():
    if not __debug__ or sys.argv[1:] not in (['--check'], ['--run']):
        raise SystemExit('use --check or --run with assertions enabled')
    assert c.sha(base.__file__) == '4c7a9667dfdc20024fa8dcd4124a94ecef39aeba2d27426ce9cdca7c4843a29f'
    assert c.sha(worker) == 'd336afbb248c54abea78970926c55b8906dab540fb8a0718a8896f75a9c6c5b3'
    compile(worker.read_bytes(), str(worker), 'exec')
    original = base.sim
    base.sim = base.here/'sim_probe09.py'
    base.checks[base.sim] = '05d939f3ba24a6fc014d9ac930d465dca317c79c5818b88e77f148e0e161fe5e'
    extra = """  if e==5:
   X.PhysxContactReportAPI.Apply(st.GetPrimAtPath(path+'/Stock/sku_017')).CreateThresholdAttr().Set(0)
"""
    assert base.sim.read_text().replace(extra,'') == original.read_text()
    compile(base.sim.read_bytes(), str(base.sim), 'exec')
    assert c.sha('combined08_dev/design.json') == 'a3574b6bd57193a7fccf550fee4ad632f9ba710037e6fb1c2257c519269ec721'
    locks = []
    if sys.argv[1] == '--run':
        for _ in range(145):
            base.guard()
            done = Path('resume08.log').read_text().splitlines()[-1].split()
            if len(done)==3 and done[0]=='REGRESSION_DONE' and done[2]=='72':
                break
            time.sleep(10)
        else:
            raise TimeoutError('waiting for resume08')
        time.sleep(1)
        for key in ('corpus05', 'plan', 'audit', 'collector_0', 'collector_1'):
            lock = open(key+'.lock', 'r+')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(lock)
    base.guard()
    assert (base.here/'paired06.log').read_text().strip().endswith('DEV_FINISHED')
    prev = base.out/'fresh5'
    r = c.read(prev/'dev_only.json')
    assert r['rows'][5]['reason'] == 'unstable_start' and r['pairs'][0]['sku017_deg'] > 1
    job = base.prepare()['jobs']['fresh5']
    assert job == c.read(prev/'done_corpus05.json')
    group = job['groups'][0]
    job.update(file=worker.name, sha=c.sha(worker), tag='probe09_dev')
    jobs = {f'lane{span}z{z}':dict(job,reset_z_mm=z,span=span) for z in (0,2) for span in (3,1)}
    print('PRECHECK', c.sha(worker), flush=True)
    if not locks:
        return
    out.mkdir(exist_ok=True)
    design = dict(dev_only=True, original=c.sha(base.plan), script=c.sha(__file__), sim=c.sha(base.sim), jobs=jobs)
    if not (out/'design.json').exists():
        c.publish(out/'design.json', design)
    assert c.read(out/'design.json') == design
    base.out = out
    for name, job in jobs.items():
        base.guard()
        base.cases[name] = (1,)
        w = out/name
        if not w.exists():
            base.simulate(name, job, locks)
        assert c.read(w/'done_probe09_dev.json') == job
        log = (w/'kit.log').read_text(errors='replace')
        assert 'RESET_ONLY' in log and not any(x in log for x in (
            '[Error]', 'will miss interactions', 'buffer overflow', 'out of memory', 'CUDA error', 'Traceback'))
        rec = c.read(w/'diagnostic.json')
        assert rec['sha'] == c.sha(w/'trace.npz') and rec['accepted'] is False
        with np.load(w/'trace.npz') as a:
            assert a['poses'].shape == (667,8,108,7)
            ref = base.here/'reset07_dev'/('drop'+str(job['reset_z_mm']))/'trace.npz'
            with np.load(ref) as z:
                np.testing.assert_array_equal(a['requested'],z['requested'])
                np.testing.assert_array_equal(a['offsets'],z['offsets'])
                diff = a['before']-z['before']
                if job['span']==1:
                    for e,g in enumerate(group):
                        k = g['sku']*3
                        diff[e,k+1:k+3,0] = 0
                assert not diff.any()
                print('STEP175_DELTA',np.max(abs(a['poses'][174]-z['poses'][-1])),flush=True)
            assert a['rear_contacts'].shape == (len(a['actors']),9)
            print('SENSOR',len(a['actors']),np.unique(a['actors']),flush=True)
        print(name, {k:v for k,v in rec.items() if k not in ('station','final_station','robot_contacts')},
              'robot_contacts',len(rec['robot_contacts']),flush=True)
    print('DEV_RESET_DONE', flush=True)


if __name__ == '__main__':
    run()
