"""Development only. Replay the two frozen perturbation scales from the same demo idle."""
import fcntl
import json
import os
import shutil
import subprocess as sp
import sys
import numpy as np
import repair_fresh as driver
from paired_holdout import root, here, sha

base = root/'fixed_route03'
target = root/'uniform_route04'
prev = root/'route03.PMKFMhp2'
demo = root/'episode-000-agl3qvy9/ep_000.npz'
calibration = root/'reference96/recovery_v01/shelf_calibration.json'
ids = list(range(180))


def read(p):
    return json.loads(p.read_bytes())


def verify():
    assert __debug__ and 'PYTHONOPTIMIZE' not in os.environ and root == root.cwd()
    assert driver.matched and driver.fixed_station and driver.improved
    assert os.environ['DEV_DUFF_ORIGIN']=='1' and 'CUDA_VISIBLE_DEVICES' not in os.environ
    assert sha(here/'uniform.sha256') == sys.argv[2]
    assert sha(prev/'duff.sha256') == '5501f53a5a5d36b776eb1ff5d6e826276d5c43985e1ef8f74cd6128f6d1b9382'
    for d, name in [(here,'uniform.sha256'), (prev,'duff.sha256')]:
        sp.run(['sha256sum','--quiet','-c',name],cwd=d,check=True)
    assert sha(base/'protocol.json') == 'd853afb6083ee2b17449ab9961732d583b3d4ab0782e44e58a9d314533940f45'
    assert sha(demo) == '62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070'
    assert sha(calibration) == '2d798aa609a21668c2d468d859be68ecc6621f3a0fbd58f8dc73fe0784d10971'
    assert sha(root/'uniform36a/00/pose0.json') == '6354014251c6e632b91b2290cbdf7a7c9815dbaf024a8a50b6a93c026c9a3f8c'
    assert sha(root/'uniform36a/00/pose86.json') == '2745014a11cdc6850cdbdeb8e37d01754b88829a002522e4b1e5c8d9b46e0e35'
    assert sp.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],
                           text=True).strip() == 'GPU-00000000-0000-0000-0000-000000000000'
    assert shutil.disk_usage(root).free > 55*2**30 and not target.is_symlink()
    assert not (target/'results.json').exists() and not (target/'pause_after_trial').exists()
    assert (sys.argv[1]=='--resume') == target.exists()
    p = driver.plan()
    assert p['development_only'] and [r['id'] for r in p['rows']]==ids
    assert not set(p['reserved_seeds']).intersection(r['seed'] for r in p['rows'])
    old = read(base/'protocol.json')
    assert old['run_ids']==ids
    assert old == dict(p, worker=sha(prev/'dev_pair_worker.py'), launcher=sha(prev/'repair_fresh.py'),
                       control=sha(prev/'duff_control.py'), run_ids=ids,
                       baseline_results=sha(driver.out.parent/'fixed_base01/results.json'))
    return dict(p,run_ids=ids,control=sha(here/'duff_control.py'),recorder=sha(here/'uniform_record04.py'),
                parent_protocol=sha(base/'protocol.json'),source_sha=sys.argv[2],reference=sha(demo))


def compare(a,b,j,record):
    assert all(record[k]==j[k] for k in ('id','seed','sku'))
    for k,v in record['hashes'].items():
        assert sha(a/k)==v
    result = read(b/'result.json')
    passed = result['passed']
    if not (b/'events04.json').is_file():
        assert not passed and not (b/'movie.npz').exists() and result['reason']
        return dict(stopped=result['reason'],handoff_frame=None)
    events = read(b/'events04.json')
    old, new = [read(d/'station.json') for d in (a,b)]
    assert old['job']==new['job']==j and old['errors']==new['errors']
    for k in ('lift_reference_m','trace_sha256','locked_joints','arm_joints'):
        assert old['lock'][k]==new['lock'][k]
    n = events['frames']
    info = dict(prior=record['handoff'],handoff_frame=n-1 if passed else None,
                **{k:v for k,v in events.items() if k!='pose'})
    with np.load(b/'relative04.npz') as z, np.load(demo) as orig:
        assert len(z['actual'])==n+1 and z['relative_links'].shape==(n+1,8,4,4)
        for k in ('actual','relative_links','relative_target','base_world','mount','origin'):
            assert np.isfinite(z[k]).all()
        np.testing.assert_array_equal(z['demo_command'],orig['action'])
        np.testing.assert_array_equal(z['demo_state'],orig['state'])
        np.testing.assert_allclose(z['archive'][:7],old['lock']['arm_reference_rad'],atol=1e-7,rtol=0)
        np.testing.assert_array_equal(new['lock']['arm_reference_rad'],orig['state'][0,:7])
        np.testing.assert_allclose(z['actual'][0,4:13],orig['state'][0,[0,1,2,3,4,5,6,7,7]],atol=1e-5,rtol=0)
        np.testing.assert_array_equal(z['station_err'],new['errors'])
        np.testing.assert_array_equal(z['variation'],np.random.default_rng(j['seed']).uniform(-1,1,2)*
                                     [.006,.002]*(2 if b.parents[1].name=='transfer_double' else 1))
        if not passed:
            assert result['reason']
            return info
        assert not events['stopped'] and not events['collision'] and z['valid'].all()
        assert set(events['pose'])=={'0','86'} and events['first_exit6'] is not None
        assert events['first_lost'] is None and events['first_bound_command'] is not None
        start = read(b/'start.json')
        archive = read(calibration)['profiles'][start['case']]
        np.testing.assert_allclose(z['archive'][7],archive['measured_jaw_m'],atol=1e-7,rtol=0)
        np.testing.assert_array_equal(z['origin'][:3,3],start['foot'])
        np.testing.assert_allclose(z['relative_links'][86],[start['links'][s] for s in z['names']],rtol=0,atol=2e-6)
        with np.load(b/'movie.npz') as movie, np.load(b/'post_step.npz') as post:
            np.testing.assert_array_equal(z['sent'],movie['action'])
            np.testing.assert_array_equal(z['sent'][:86],orig['action'][:86])
            np.testing.assert_array_equal(z['held'],movie['held'])
            np.testing.assert_array_equal(z['clearance'],movie['clearance'])
            np.testing.assert_array_equal(z['actual'][1:,4:11],post['after'][:,:7])
            np.testing.assert_allclose(z['actual'][1:,11:13].mean(1),post['after'][:,7],atol=1e-7,rtol=0)
        logs = list(map(json.loads,(b/'trace.jsonl').read_text().splitlines()))
        i = events['first_bound_command']
        assert len(logs)==result['steps']==n-94 and i>=100
        assert z['held'][i-14:].all() and z['attached'][i:].all()
        assert np.array_equal(np.flatnonzero(z['source']=='dwell'),np.arange(i-8,i))
        idx = np.r_[86:i-8,i:n]
        np.testing.assert_array_equal(z['step'][idx],np.arange(len(logs)))
        np.testing.assert_array_equal(z['raw'][idx],[r['raw'] for r in logs])
        np.testing.assert_allclose(z['sent'][idx,:7],[r['limited'] for r in logs],rtol=0,atol=2e-7)
    return info


def run():
    with (root/'collect.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p = verify()
        p['baseline_results'] = sha(base/'results.json')
        assert (prev/'queue.log').read_text().splitlines()[-1]=='finished '+p['baseline_results']
        prior = read(base/'results.json')
        for c in p['conditions']:
            assert [r['id'] for r in prior[c]]==ids
            assert all(j['seed']==r['seed'] and j['sku']==r['sku'] for j,r in zip(p['rows'],prior[c]))
        if sys.argv[1]=='--resume':
            assert read(target/'protocol.json') == p
        else:
            target.mkdir()
            with (target/'protocol.json').open('x') as stream:
                json.dump(p,stream,allow_nan=False)
        driver.lock,driver.prior,driver.p,driver.base,driver.out = lock,prior,p,base,target
        result = {c:driver.lane(i) for i,c in enumerate(p['conditions'],1)}
        assert all([r['id'] for r in rows]==ids for rows in result.values())
        payload = json.dumps(result,allow_nan=False)
        with (target/'results.json').open('x') as stream:
            stream.write(payload)
        print('finished',sha(target/'results.json'),flush=True)


if __name__=='__main__':
    assert sys.argv[1] in ('--check','--run','--resume')
    verify()
    print('verified',sys.argv[2],len(ids),flush=True)
    if sys.argv[1]!='--check':
        print('waiting collect.lock',flush=True)
        run()
