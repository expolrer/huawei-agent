"""Locked full-arm development regression, isolated from the corpus and supervisor."""
import fcntl
import time
import sys
from types import FunctionType

import numpy as np
import paired06 as base

c = base.c
out = base.here/'level12_dev'
worker = base.here/'pick_level12.py'
digest = 'e180e23d6a428b295134be4442101225dadaf6afc4be984c1a24627392fcc3df'


def preflight():
    base.guard()
    assert c.sha(base.__file__) == '4c7a9667dfdc20024fa8dcd4124a94ecef39aeba2d27426ce9cdca7c4843a29f'
    assert c.sha(worker) == digest
    old = (base.here/c.file).read_text()
    assert c.sha(base.here/c.file)=='3e82fc7f2c03715580572e30a034980429902297a287aab35b73009f0d98670d'
    revised = old
    for a,b in [[" rt,tgt=setarm(ys,lvs);setstock(cuda(before))\n sim.step(steps=175)\n poses=posecheck(ks,rt,tgt);init=arr(stock())"," # Preserve the original full-lane offsets; remove residual tilt from the prior settle.\n reset=before.copy()\n canonical=np.asarray([o['q'] for o in items],dtype=np.float32)[:,[1,2,3,0]]\n assert np.min(abs((reset[:,:,3:]*canonical).sum(-1)))>.99999\n reset[:,:,3:]=canonical\n reset[:,:,2]=np.array([.18+.4*o['level'] for o in items])\n rt,tgt=setarm(ys,lvs)\n setstock(cuda(reset))\n sim.step(steps=175)\n poses=posecheck(ks,rt,tgt);init=arr(stock())\n # Retain the settled readback; set both arms and fingers before the first observation.\n archived=arr(arm.get_dof_positions())\n for key,limit in [('mount_mm',1),('link_mm',1),('base_mm',1),('lift_mm',1),('angle_deg',.5),('q_rad',np.radians(.5))]:\n  assert max(p[key] for p in poses)<limit\n rt,tgt=setarm(ys,lvs)\n sim.get_physics_simulation_view().update_articulations_kinematic()\n np.testing.assert_array_equal(arr(arm.get_dof_positions()),arr(tgt))\n np.testing.assert_array_equal(init,arr(stock()))\n poses=posecheck(ks,rt,tgt)\n ready=arr(arm.get_dof_positions())\n start_world=arr(arm.get_root_transforms())\n def link_sample():\n  a=arr(arm.get_link_transforms())[:,lsense].copy()\n  a[:,:,:3]-=offsets[:,None]\n  return a\n ready_links=link_sample()"],["  hist['state'].append(joint16())","  hist['state'].append(joint16())\n  if t==0:\n   np.testing.assert_array_equal(hist['state'][0],np.broadcast_to(hist['state'][0][0],(N,16)))\n   np.testing.assert_allclose(hist['state'][0],np.broadcast_to(READY_Q16,(N,16)),atol=2.e-7,rtol=0)\n  if phase=='approach' and labels[t-1]=='prepare':\n   np.savez_compressed(dest/'stations.npz',links=ref['links'],dof_names=names,\n       original=before,reset=reset,settled=init,offsets=offsets,archived=archived,requested=arr(tgt),\n       standby=ready,root=start_world,standby_links=ready_links,approach=arr(arm.get_dof_positions()),\n       approach_root=arr(arm.get_root_transforms()),approach_links=link_sample(),approach_frame=t)"]]:
        assert revised.count(a)==1
        revised=revised.replace(a,b)
    assert revised.strip()==worker.read_text().strip()
    assert c.sha("single10.log")=="60ee5f943594e41b8907e1a6abe8d7b0c6c2daf6a4ebc3701e2d56216718e0e8"
    assert c.sha("probe11.py")=="ebf36398f036235974efb78e7a505262247d388c51c314fabec51412015df934"
    assert c.sha("probe11_dev/level0/trace.npz")=="7346e8513c27eb2781b7360d3a1b1aad625ee9c47d07a3427fadcb42b1971d50"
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
    with np.load(new/'stations.npz') as a,np.load(new/'motion.npz') as b:
        np.testing.assert_array_equal(a['settled'],b['start_stock'])
        np.testing.assert_array_equal(a['standby'],a['requested'])
        np.testing.assert_array_equal(a['original'][:,:,:2],a['reset'][:,:,:2])
        assert a['approach_frame']==np.flatnonzero(b['labels']=='approach')[0]
        assert np.ptp(b['state'][0,:,:8],axis=0).max()==0.
        pair['stations_sha']=c.sha(new/'stations.npz')
    if rows[e]['id']==3821:
        with np.load(new/'motion.npz') as motion, np.load(base.here/'probe11_dev/level0/trace.npz') as trace:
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
        for _ in range(180):
            base.guard()
            if (base.here/'probe11.log').read_text().strip().endswith('DEV_RESET_DONE'):
                break
            time.sleep(5)
        else:
            raise TimeoutError('probe11 unfinished')
        time.sleep(1)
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
