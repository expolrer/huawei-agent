"""Locked full-arm development regression, isolated from the corpus and supervisor."""
import fcntl
import sys
from types import FunctionType

import numpy as np
import paired06 as base

c = base.c
out = base.here/'single10_dev'
worker = base.here/'pick_single10.py'
digest = 'e58919316d8b6423ffbf70631d184d55ce8657ded4da58d8ead1b237570485c3'


def preflight():
    base.guard()
    assert c.sha(base.__file__) == '4c7a9667dfdc20024fa8dcd4124a94ecef39aeba2d27426ce9cdca7c4843a29f'
    assert c.sha(worker) == digest
    old = (base.here/c.file).read_text()
    assert c.sha(base.here/c.file)=='3e82fc7f2c03715580572e30a034980429902297a287aab35b73009f0d98670d'
    revised = old.replace('before[e,j:j+3,0]', 'before[e,j,0]').replace(
        '# Shift the full lane in depth; perturb the selected product laterally.',
        '# Development only: leave non-target items at the original settled positions.')
    assert old.count('before[e,j:j+3,0]')==1 and worker.read_text().strip()==revised.strip()
    assert c.sha('resume08.py')=='b1ab1b650bba06d047604861123bcd6432465de23f77fdf2417011905e86c153'
    assert c.sha('resume08.log')=='e0f23920253d9d4588afcab8eb08064ff07c87026a7b5438f11c30fca2e3ea9e'
    assert c.sha('probe09.log')=='e808c974f1ed4cd96255f647ccbfadd5f19635e39fe52c90712e13451dd2a90f'
    from resume08 import compare
    base.compare = compare
    for span,sha in ((1,'0dcdb3976fe55a0ab1748ce82bd451a7905d4ed36760187d6d9f4d39019988e2'),
                     (3,'b463fca823fb97a7a7b03ae569f78f430f7117318ce1e1d725ccd7079e59b6ff')):
        folder=base.here/'probe09_dev'/f'lane{span}z0'
        obs=c.read(folder/'diagnostic.json')
        assert c.sha(folder/'trace.npz')==obs['sha']==sha and not obs['robot_contacts']
        assert max(obs['peak_deg'])<.05 if span==1 else obs['first_over_1deg']==36
    compile(worker.read_bytes(), str(worker), 'exec')
    assert (base.here/'reset07.log').read_text().strip().endswith('DEV_RESET_DONE')
    for dz, h in [(0, '855d594444fd3943c0fee2ce86547e3be0a8b66f69159a601272c8a85d205213'),
                  (2, '7080d03a46bfb38a295e391e8f7025886eb00b22782b3bc5d9b780ae66836343')]:
        d = base.here/'reset07_dev'/f'drop{dz}'
        rec = c.read(d/'diagnostic.json')
        assert rec['sha'] == h == c.sha(d/'trace.npz') and not rec['robot_contacts']
        assert (rec['rear_deg'] > 1 if not dz else max(rec['peak_deg']) < .11)
    dev = c.read(base.out/'prefix41/dev_only.json')
    assert len(dev['rows']) == 32 and all(t['ok'] for t in dev['rows'])
    assert dev['rows'][25]['id'] == 3777 and not c.read(base.out/'prefix42/dev_only.json')['rows'][25]['ok']
    plan = c.read(base.plan)
    assert plan['jobs'] == c.jobs(c.dataset(), False)
    cases = {}
    for i, job in enumerate(plan['jobs']):
        for n, group in enumerate(job['groups']):
            if not all(g['split'] == 'train' for g in group):
                continue
            for e, g in enumerate(group):
                if g['sku'] == 33 or g['id'] == 3821:
                    cases[g['id']] = (i, n, e, group)
    order = (3821, 3777, 3633, 3669, 3705, 3741, 3813, 3849, 3885)
    assert set(order) == set(cases)
    tasks = {}
    for uid in order:
        i, n, e, group = cases[uid]
        assert len(group) == 8 and group[e]['id'] == uid
        if uid != 3821:
            assert group[e]['adj']['pinch'] == .034
            group[e]['adj']['pinch'] = .033
        task = dict(plan['jobs'][i], file=worker.name, sha=digest, groups=[group])
        assert task['finish'] and task['tag'] == 'corpus05'
        tasks[str(uid)] = dict(index=i, group=n, env=e, job=task)
    assert len({r['id'] for t in tasks.values() for r in t['job']['groups'][0]}) == 72
    return dict(dev_only=True, code=c.sha(__file__), original=c.sha(base.plan), tasks=tasks)


def audit(folder, task):
    i, n, e, job = (task[k] for k in ('index','group','env','job'))
    assert c.read(folder/'done_corpus05.json') == job
    assert c.sha(worker) == job['sha'] == digest
    log = (folder/'kit.log').read_text(errors='replace')
    assert 'SAVED corpus05_000' in log and not any(x in log for x in (
        '[Error]', 'will miss interactions', 'buffer overflow', 'out of memory', 'CUDA error', 'Traceback'))
    new = folder/'corpus05_000'
    old = base.here/f'c05_{i}'/f'corpus05_{n:03}'
    assert c.sha(old/'motion.npz') == c.read(old/'results.json')['sha']
    path = new/'results.json'
    r = c.read(path)
    assert r['worker'] == i
    # Use the exact pinned QA code with its collector filename bound to this version only.
    fn = base.reject_start05.verify if any(x['frames']==0 for x in r['rows']) else c.verify
    check = FunctionType(fn.__code__, dict(fn.__globals__, file=worker.name))
    rows = check(path, job, job['groups'][0])
    pair = base.compare(old, new, e, None if rows[e]['sku']==5 else .033)
    if rows[e]['id']==3821:
        with np.load(new/'motion.npz') as motion, np.load(base.here/'probe09_dev/lane1z0/trace.npz') as trace:
            pair['reset_max_abs'] = float(np.max(abs(motion['start_stock']-trace['poses'][174])))
            # Keep this diagnostic separate from collection QA, even on full success.
            np.testing.assert_array_equal(motion['start_stock'],trace['poses'][174])
    return dict(dev_only=True, plan=c.sha(out/'design.json'), pose=c.sha(folder/'pose2.json'),
                rows=rows, pair=pair)


def main():
    if not __debug__ or sys.argv[1:] not in (['--check'], ['--run']):
        raise SystemExit('use --check or --run with assertions enabled')
    locks = []
    if sys.argv[1]=='--run':
        for key in ('corpus05','plan','audit','collector_0','collector_1'):
            f = open(key+'.lock','r+')
            fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(f)
    design = preflight()
    print('CHECKED', list(design['tasks']), flush=True)
    if not locks:
        return
    out.mkdir(exist_ok=True)
    if not (out/'design.json').exists():
        c.publish(out/'design.json', design)
    assert design == c.read(out/'design.json')
    base.out = out
    rows = []
    for key, task in design['tasks'].items():
        name = 'regress'+key
        base.cases[name] = (task['index'],)
        base.guard()
        folder = out/name
        if not folder.exists():
            base.simulate(name, task['job'], locks)
        rec = audit(folder, task)
        path = folder/'dev_only.json'
        if not path.exists():
            c.publish(path, rec)
        assert c.read(path) == rec
        rows.extend(rec['rows'])
        print('DEV_ONLY', key, sum(r['ok'] for r in rec['rows']), rec['rows'][task['env']], rec['pair'],flush=True)
    print('REGRESSION_DONE',sum(r['ok'] for r in rows),len(rows),flush=True)


if __name__=='__main__':
    main()
