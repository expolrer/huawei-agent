"""Isolated training-split failure probes. Never publish a collection or review."""
import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

here = Path(__file__).resolve().parent
os.chdir(here)
sys.path[:0] = [str(here), str(here.parent / 'split88_1226')]
import corpus05 as c
import lease
import reject_start05

out = here / 'paired06_dev'
sim = here / 'sim_4090.py'
source = here / 'corpus05'
plan = source / 'plan.json'
attempts = source / 'c05_attempts.json'
checks = {
    plan: 'e8f0bebc89216c549897cc9924d416e1830060142c7868d306685865aff321c4',
    attempts: '37dd174073e7056a8d394f10b9e41f64488809f3ff6e5e5075fbe2fcfeb00461',
    sim: '57d6d26bac9d8392d2462a1f57a44d51285d4d0105c854a42af7483283033f31',
    Path(c.__file__): 'b024b90789e99ecc1102919250c4bb9ebd0d7a61defd1203253d6c2fbf3dea1a',
    Path(reject_start05.__file__): '12b305131a4575aa899849af5059ba5c12c2eea56aba2c5c7ec684e2fc81001e',
}
# worker, first and last original zero-based group, slot, trial, new pinch
cases = {'fresh5': (1, 13, 13, 5, 3821, None),
         'prefix41': (0, 8, 11, 1, 3777, .033),
         'prefix42': (0, 8, 11, 1, 3777, .032)}


def guard():
    c.guard()
    lease.guard()
    assert all(c.sha(p) == h for p, h in checks.items())
    for d in (here, here.parent, out, lease.base, here.parent / 'watch88_1227'):
        assert not any((d / f).exists() for f in ('PAUSE', 'BUILDING', 'MIGRATING'))
    assert not (source / 'review.json').exists() and not any(here.glob('*/job.json'))
    assert not any(out.glob('*/job.json'))
    assert (lease.base / 'dex4090_start05.log').read_text().strip().endswith('BLOCKED_COLLECTION')
    assert c.read('../watch88_1227/status.json')['state'] == 'qa_issue'


def prepare():
    guard()
    base = c.read(plan)
    assert base['pins'] == c.pins and base['jobs'] == c.jobs(c.dataset(), False)
    rows = c.read(attempts)
    assert len(rows) == 400
    assert [(r['id'], r['split'], r['reason']) for r in rows if not r['ok']] == [
        (3777, 'train', 'force'), (3821, 'train', 'unstable_start')]
    jobs = {}
    for name, (i, lo, hi, e, uid, pinch) in cases.items():
        job = copy.deepcopy(base['jobs'][i])
        job['groups'] = job['groups'][lo:hi+1]
        assert job['finish'] and job['tag'] == 'corpus05'
        assert all(len(g) == 8 and all(r['split'] == 'train' for r in g) for g in job['groups'])
        target = job['groups'][-1][e]
        assert target['id'] == uid and target['sku'] in (5, 33)
        if pinch is not None:
            assert target['adj']['pinch'] == .034
            target['adj']['pinch'] = pinch
        jobs[name] = job
    return dict(dev_only=True, code=c.sha(__file__), original=c.sha(plan),
                failures=c.sha(attempts), worker=c.sha(sim), jobs=jobs)


def verify(folder, job, group, i):
    result = folder / 'results.json'
    doc = c.read(result)
    assert doc['worker'] == i
    fn = reject_start05.verify if any(r['frames'] == 0 for r in doc['rows']) else c.verify
    return fn(result, job, group)


def compare(old, new, e, pinch):
    with np.load(old / 'motion.npz') as a, np.load(new / 'motion.npz') as b:
        for key in ('labels', 'offsets', 'goal', 'sku', 'seed', 'scale'):
            np.testing.assert_array_equal(a[key], b[key])
        change = np.nonzero(a['action'] != b['action'])
        if pinch is not None:
            assert set(change[1]) == {e} and set(change[2]) == {7} and change[0].min() == 112
            assert np.isclose(b['action'][-1, e, 7], .074 - pinch)
        else:
            assert not len(change[0])
        q0, q1 = a['start_stock'][e], b['start_stock'][e]
        assert np.isfinite(q1).all() and q0.shape == q1.shape == (108, 7)
        angles = np.degrees(np.arccos(np.clip(1 - 2*(q1[:, 3:5]**2).sum(1), -1, 1)))
        idx = 3 * int(b['sku'][e])
        pre = min(int(a['count'][e]), int(b['count'][e]), 112)
        return dict(old=c.sha(old / 'results.json'), new=c.sha(new / 'results.json'),
                    max_stock_mm=float(1000*np.linalg.norm(q1[:, :3]-q0[:, :3], axis=1).max()),
                    target_mm=float(1000*np.linalg.norm(q1[idx, :3]-q0[idx, :3])),
                    max_tilt_deg=float(angles.max()), sku017_deg=float(angles[17]),
                    before_close=pre, state_diff=None if not pre else
                    np.max(abs(a['state'][:pre, e]-b['state'][:pre, e]), axis=0).tolist())


def audit(name, job):
    w = out / name
    i, lo, hi, e, uid, pinch = cases[name]
    assert c.read(w / 'done_corpus05.json') == job
    log = (w / 'kit.log').read_text(errors='replace')
    assert not any(x in log for x in ('[Error]', 'will miss interactions', 'buffer overflow',
                                      'out of memory', 'CUDA error', 'Traceback (most recent call last)'))
    rows = []
    pairs = []
    for n, group in enumerate(job['groups']):
        old = here / f'c05_{i}/corpus05_{lo+n:03}'
        new = w / f'corpus05_{n:03}'
        assert c.sha(old / 'motion.npz') == c.read(old / 'results.json')['sha']
        rows.extend(verify(new, job, group, i))
        pairs.append(compare(old, new, e, pinch if lo+n == hi else None))
    target = next(r for r in rows if r['id'] == uid)
    print('DEV_ONLY', name, target, pairs[-1], flush=True)
    return dict(dev_only=True, plan=c.sha(out / 'design.json'), poses=c.sha(w / 'pose2.json'),
                rows=rows, pairs=pairs)


def simulate(name, job, locks):
    i = cases[name][0]
    w = out / name
    assert not w.exists()
    with lease.lease('dev06_' + name, 8400) as (gpu, start):
        guard()
        w.mkdir()
        with (w / 'kit.log').open('xb') as log:
            cmd = ['nice', '-n', '7', sys.executable, '-Bu', str(sim), '8', 'pick', str(w), str(i)]
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=lease.env(),
                                 pass_fds=(gpu.fileno(), locks[3+i].fileno()))
            try:
                with (w / 'pid').open('x') as f:
                    print(p.pid, file=f)
                for _ in range(320):
                    assert p.poll() is None, p.returncode
                    if 'PICK_READY' in (w / 'kit.log').read_text(errors='replace'):
                        break
                    time.sleep(2)
                else:
                    raise TimeoutError(name)
                pose = c.read(w / 'pose2.json')
                assert pose['card'] == 2 and pose['N'] == 8 and pose['stage'] == c.stage
                assert '4090' in pose['gpu'] and pose['drift_mm'] < 3
                lease.ready(start)
                guard()
                c.publish(w / 'job.json', job)
                print('SENT', name, p.pid, len(job['groups']), flush=True)
                assert p.wait() == 0
            finally:
                if p.poll() is None:
                    (w / 'stop').touch(exist_ok=True)
                    p.wait()


def main():
    if not __debug__ or sys.argv[1:] not in (['--check'], ['--run']):
        raise SystemExit('use --check or --run with assertions enabled')
    locks = []
    if sys.argv[1] == '--run':
        for key in ('corpus05', 'plan', 'audit', 'collector_0', 'collector_1'):
            lock = open(key + '.lock', 'r+')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(lock)
    design = prepare()
    for i, lo, hi, e, uid, _ in (cases['fresh5'], cases['prefix41']):
        job = c.read(plan)['jobs'][i]
        for n in range(lo, hi+1):
            d = here / f'c05_{i}/corpus05_{n:03}'
            rows = verify(d, job, job['groups'][n], i)
            assert [r['id'] for r in rows if not r['ok']] == ([uid] if n == hi else [])
            compare(d, d, e, None)
        print('VERIFIED', i, lo, hi, uid, rows[e]['reason'], flush=True)
    if not locks:
        return
    out.mkdir(exist_ok=True)
    if not (out / 'design.json').exists():
        c.publish(out / 'design.json', design)
    assert c.read(out / 'design.json') == design
    for name, job in design['jobs'].items():
        guard()
        w = out / name
        if not w.exists():
            simulate(name, job, locks)
        result = audit(name, job)
        record = w / 'dev_only.json'
        if not record.exists():
            c.publish(record, result)
        assert c.read(record) == result
    print('DEV_FINISHED', flush=True)


if __name__ == '__main__':
    main()
