"""Read-only, one process per development cohort on 88."""
import json
import os
from pathlib import Path
import sys

import numpy as np

milk = sys.argv[1] == 'milk'
depth = sys.argv[1] == 'depth'
coverage = sys.argv[1] in ('coverage','lowcoverage')
lower = sys.argv[1] in ('lower','lowcoverage')
deeper = lower or sys.argv[1]=='deeper'
wide = 11 if deeper or coverage or sys.argv[1]=='wide11' else sys.argv[1] == 'wide'
measured = bool(wide) or sys.argv[1] == 'measured'
diagonal = measured or sys.argv[1] == 'diagonal'
assert sys.argv[1] in ('jaw', 'milk','depth','diagonal','measured','wide','wide11','deeper','lower','coverage','lowcoverage') and sys.argv[2:] in ([], ['--baseline'])
code = Path('code.25W4tMPG' if depth else 'code.2iguC8RX' if milk else 'code.6e7mZcsx')
if diagonal:
    code = Path('code.DRwqyb2G' if wide else 'code.HTZLLz52' if measured else 'code.wgEILiH9')
    if wide==11:
        code=Path('code.69dtpy8n')
    if deeper:
        code=Path('code.CtdzKfPw' if lower else 'code.JlcxCtQZ')
    if coverage:
        code=Path('code.tZp9jmtK' if lower else 'code.X4YL0D4l')
os.environ['DEV_COVERAGE']=str(int(coverage))
sys.path.insert(0, str(code))
os.environ.update(DEV_MILK_OUT=str(int(milk)), DEV_JAW_PAIR=str(int(sys.argv[1]=='jaw')),
                  DEV_CARRY_OUT=str(int(diagonal)), DEV_DIAGONAL=str(int(diagonal)),
                  DEV_MEASURED_LIFT=str(int(measured)), DEV_WIDE_LIFT=str(int(wide)),
                  DEV_DEPTH=str(int(depth)),DEV_DEEPER=str(int(deeper and not lower)),DEV_LOWER=str(int(lower)))
from repair_fresh import plan, out, data, sha, review, offset_review


def read(path):
    return json.loads(path.read_bytes())


def trace(d):
    rows = list(map(json.loads, (d/'trace.jsonl').read_text().splitlines()))
    assert rows and [r['step'] for r in rows] == list(range(len(rows)))
    return rows


def verify(d, job, scale):
    r = review(d, job)
    samples = list(map(json.loads, (d/'mask_audit.jsonl').read_text().splitlines()))
    assert samples
    r.update(mask_steps=len(samples), mask_misses=sum(s['hit']==0 for s in samples))
    offset_review(d, job, scale, r)
    return r


def depth_prefix(a,b,old,new):
    from lift_path import kinematics
    from lateral_rgbd import estimate
    from rgbd_segment import Segment
    from depth_brake import stop_gap
    fk,_=kinematics(Path.cwd())
    info=read(b/'lateral.json')
    with np.load(a/'initial.npz') as x,np.load(b/'initial.npz') as y:
        keys=['head_rgb','head_depth_raw_mm','head_intrinsic_cv','head_cam2world_gl']
        for key in keys:
            np.testing.assert_array_equal(x[key],y[key])
        xy,ratio,radius=estimate(*(y[k] for k in keys),Segment(data/'rgbd_front01'))
    np.testing.assert_allclose(xy,info['center'],atol=1e-6,rtol=0)
    assert ratio>=.75 and 32<=radius<=39
    torso=np.array(info['torso'])
    center=torso[:2,0]@(xy/1000-torso[:2,3])
    log=b/'brake.jsonl'
    events=list(map(json.loads,log.read_text().splitlines())) if log.exists() else []
    steps=[e['step'] for e in events]
    assert steps==sorted(set(steps))
    end=steps[0] if steps else len(old)
    assert len(new)>=end and old[:end]==new[:end]
    if not steps:
        assert new==old
    else:
        assert old[end]['raw']==new[end]['raw']
    for e in events:
        i=e['step']
        assert i>=2 and not new[i]['held'] and not new[i]['attached']
        assert abs(center-e['center_m'])<1e-9
        q=np.array(new[i-1]['limited'])
        v=(q-new[i-2]['limited'])*20
        requested=np.array(e['requested'])
        sent=np.array(e['sent'])
        np.testing.assert_allclose(sent,np.sign(v)*np.maximum(abs(v)-.125,0),atol=1e-8,rtol=0)
        np.testing.assert_allclose(new[i]['limited'],q+sent/20,atol=1e-8,rtol=0)
        assert stop_gap(fk,q+requested/20,requested,center)<.009
        assert stop_gap(fk,q+sent/20,sent,center)>=.009
    print('brake steps',steps)
    return 86+end if steps else 86


def compare(a, b):
    if deeper:
        batch=b.parents[2]
        extra=batch.name=='carry_lowcoverage01'
        ref=out.parent/('carry_coverage01' if extra else 'carry_wide11')
        a=ref/b.relative_to(batch)
        digest=sha(ref/'results.json')
        if extra:
            assert (Path('carry_coverage01.log').read_text().splitlines()[-1]=='finished '+digest)
            assert read(ref/'protocol.json')['run_ids']==p['run_ids']
        else:
            assert digest=='3b048e074bb9e045c2a2acc03c9f032da9cb25cde89b22e6744fc22dc3c7d906'
        from repair_fresh import verify_deeper
        verify_deeper(a,b)
    for name in ('station.json', 'alignment.json', 'start.json'):
        assert read(a/name) == read(b/name), name
    old, new = trace(a), trace(b)
    if depth:
        end=depth_prefix(a,b,old,new)
    elif milk or diagonal:
        t = next((r['step'] for r in (new if deeper else old) if r['attached']),None)
        if deeper and t is None:
            assert not read(b/'result.json')['passed']
            with np.load(a/'movie.npz') as x,np.load(b/'movie.npz') as y:
                for key in ('action','state','held','clearance'):
                    np.testing.assert_array_equal(x[key][:182],y[key][:182])
            print('stopped before lift')
            return
        prefix = 96 if deeper else t
        assert old[:prefix] == new[:prefix] and new[t]['attached']
        end = 94+t
        from outward_lift import outward
        from lift_path import kinematics
        q = np.array(new[t-1]['limited'])
        fk = kinematics(Path.cwd())[0]
        if diagonal:
            from audit_carry_pose import audit
            with np.load(a/'post_step.npz') as ref, np.load(b/'post_step.npz') as log:
                common=182 if deeper else end
                assert len(ref['after'])>=common and len(log['after'])>=end
                np.testing.assert_array_equal(ref['after'][:common],log['after'][:common])
                if deeper:
                    close=86+next(r['step'] for r in new if r['jaw']<0)
                    delta=fk(log['after'][close,:7])[0]-fk(ref['after'][close,:7])[0]
                    print('close delta mm',delta*1000)
                now=log['after'][end-1,:7].astype(float)
            previous=q
            if measured:
                assert np.max(abs(now-q))<.01
                q=now
            path = outward(fk, q, diagonal=True, **({'wide': wide} if wide else {}))
            velocity=np.diff(np.vstack([previous,previous,q+path]),axis=0)*20
            assert abs(velocity).max()<=.9 and abs(np.diff(velocity,axis=0)).max()*20<=2.5
            mid=fk((now+q+path[0])/2)[0]-fk(now)[0]
            if measured:
                assert mid[2]>0
            u = np.arange(1,9)/8
            xyz = np.stack([fk(q+s)[0]-fk(q)[0] for s in path])
            np.testing.assert_allclose(xyz,(u*u*(3-2*u))[:,None]*[-.011 if wide==11 else -.007 if wide else -.003,0,.010],atol=1e-6,rtol=0)
            rows = audit(b)
            poses=np.load(b/'poses.npy')[end:end+9]
            with np.load(b/'geometry.npz') as g:
                inward=g['shelf'][:3,1]
            displacement=(poses[-1,:2,:3,3]-poses[0,:2,:3,3])@inward*1000
            print('first midpoint z mm',mid[2]*1000,'palm/target inward mm',displacement)
            print('measured lift ticks',len(rows)-1,'max slip mm',max(x['slip_mm'] for x in rows),
                  'min projected gap mm',min(x['projected_gap_mm'] for x in rows))
        else:
            path = outward(fk, q)
        np.testing.assert_array_equal(path, np.load(b/'outward.npy'))
        for row, shift in zip(new[t:], path):
            np.testing.assert_allclose(row['limited'], q+shift, atol=1e-6, rtol=0)
    else:
        end = 86
        assert old[0]['raw'] == new[0]['raw']
        assert old[0]['limited'] == new[0]['limited']
        for row in new:
            if row['raw'][7] < 0:
                break
            if row['raw'][7] > 0 and not row['held'] and not row['attached']:
                assert row['jaw'] == p['open_before_first_close']
    with np.load(a/'movie.npz') as x, np.load(b/'movie.npz') as y:
        for key in ('action', 'state', 'held', 'clearance'):
            common=182 if deeper else end
            assert min(len(x[key]), len(y[key])) >= common
            np.testing.assert_array_equal(x[key][:common], y[key][:common])
        if diagonal:
            n=min(len(y['action'])-end,8)
            np.testing.assert_allclose(y['action'][end:end+n,:7], q+path[:n],atol=1e-6,rtol=0)
        if sys.argv[1]=='jaw':
            assert y['action'][86,7] == p['open_before_first_close']


p = plan()
base = data/p['baseline']
orig = read(base/'protocol.json')
for key in ('checkpoint', 'frontend', 'conditions', 'rows', 'mask', 'lift'):
    assert p[key] == orig[key], key
assert p['checkpoint'] == 'dd9a59f3b582be831c5b9eec12307a19e4e70b1035bc90cdec079b7645c3e060'
baseline = bool(sys.argv[2:])
if not baseline:
    assert read(out/'protocol.json') == p
    results = read(out/'results.json')
    assert set(results) == set(p['conditions'])
for scale, c in enumerate(p['conditions'], 1):
    if not baseline:
        assert len(results[c]) == len(p['run_ids'])
    for k, i in enumerate(p['run_ids']):
        j = p['rows'][i]
        assert j['id'] == i
        rel = Path(c)/'lift8'/f'{i:03}'
        a, b = base/rel, out/rel
        if depth or diagonal:
            assert sha(a/'result.json')==p['baseline_results'][c][k]
        before = verify(a, j, scale)
        print(c, i, before['handoff'], before['reason'])
        if not baseline:
            compare(a, b)
            after = verify(b, j, scale)
            assert results[c][k] == after
            print('after', after['held6'], after['clear17mm6'], after['handoff'], after['reason'])
if not baseline:
    print('development only', sha(out/'results.json'))
    if coverage:
        prior=out.parent/('carry_lower01' if lower else 'carry_wide11')
        old=read(prior/'protocol.json')
        records=read(prior/'results.json')
        assert sha(prior/'results.json')==p['coverage_of']
        assert old.get('lower_m',0)==p.get('lower_m',0)
        for key in ('checkpoint','frontend','conditions','rows','mask','lift','wide','measured','diagonal'):
            assert old[key]==p[key]
        ids=old['run_ids']+p['run_ids']
        assert len(ids)==len(set(ids))==15
        for scale,c in enumerate(p['conditions'],1):
            merged=records[c]+results[c]
            assert [r['id'] for r in merged]==ids
            for i,r in zip(old['run_ids'],records[c],strict=True):
                rel=Path(c)/'lift8'/f'{i:03}'
                compare(base/rel,prior/rel)
                assert verify(prior/rel,p['rows'][i],scale)==r
            for sku in ('CherrySodaCan','PepsiPETProxy','MilkCoffeeCan'):
                group=[r for r in merged if r['sku']==sku]
                assert len(group)==len({r['seed'] for r in group})==5
                print('coverage',c,sku,{k:sum(r[k] for r in group) for k in ('held6','clear17mm6','handoff')})
