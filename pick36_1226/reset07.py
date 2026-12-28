"""Restart-isolated, no arm commands: diagnose the two full-shelf reset protocols."""
from pathlib import Path
import fcntl
import sys
import numpy as np
import paired06 as base

c = base.c
out = base.here/'reset07_dev'
worker = base.here/'reset07_worker.py'


def run():
    if not __debug__ or sys.argv[1:] not in (['--check'], ['--run']):
        raise SystemExit('use --check or --run with assertions enabled')
    assert c.sha(base.__file__) == '4c7a9667dfdc20024fa8dcd4124a94ecef39aeba2d27426ce9cdca7c4843a29f'
    assert c.sha(worker) == 'fc868a7dd52411741987a4e01f21af53c48d606a143aa589b689130b7bb7eedd'
    compile(worker.read_bytes(), str(worker), 'exec')
    locks = []
    if sys.argv[1] == '--run':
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
    job.update(file=worker.name, sha=c.sha(worker), tag='reset07_dev')
    jobs = {f'drop{z}':dict(job,reset_z_mm=z) for z in (0,2)}
    print('PRECHECK', c.sha(worker), flush=True)
    if not locks:
        return
    out.mkdir(exist_ok=True)
    design = dict(dev_only=True, original=c.sha(base.plan), script=c.sha(__file__), jobs=jobs)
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
        assert c.read(w/'done_reset07_dev.json') == job
        log = (w/'kit.log').read_text(errors='replace')
        assert 'RESET_ONLY' in log and not any(x in log for x in (
            '[Error]', 'will miss interactions', 'buffer overflow', 'out of memory', 'CUDA error', 'Traceback'))
        rec = c.read(w/'diagnostic.json')
        assert rec['sha'] == c.sha(w/'trace.npz') and rec['accepted'] is False
        with np.load(w/'trace.npz') as a, np.load(prev/'corpus05_000/motion.npz') as b:
            assert a['poses'].shape == (175,8,108,7)
            if not job['reset_z_mm']:
                print('BASELINE_MAX_DIFF', np.abs(a['poses'][-1]-b['start_stock']).max(), flush=True)
            else:
                with np.load(out/'drop0/trace.npz') as z:
                    np.testing.assert_array_equal(a['before'], z['before'])
                    np.testing.assert_array_equal(a['requested'], z['requested'])
        print(name, {k:v for k,v in rec.items() if k not in ('station','robot_contacts')},
              'robot_contacts',len(rec['robot_contacts']),flush=True)
    print('DEV_RESET_DONE', flush=True)


if __name__ == '__main__':
    run()
