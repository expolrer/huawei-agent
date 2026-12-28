"""Freeze two repaired routes before paired evaluation on unseen positions."""
import concurrent.futures as cf
import fcntl, hashlib, json, os, shutil, subprocess as sp, sys, time
import numpy as np
from paired_holdout import data,root,here,sha,worker,review,offset_review,repair_plan
from lime_transfer import retreat_profile

jaw_dev=os.getenv('DEV_JAW_PAIR')=='1'
milk_dev=os.getenv('DEV_MILK_OUT')=='1'
depth_dev=os.getenv('DEV_DEPTH')=='1'
carry_dev=os.getenv('DEV_CARRY_OUT')=='1'
diagonal=os.getenv('DEV_DIAGONAL')=='1'
measured=os.getenv('DEV_MEASURED_LIFT')=='1'
wide=os.getenv('DEV_WIDE_LIFT')=='1'
if os.getenv('DEV_WIDE_LIFT')=='11':
    wide=11
assert not wide or measured
deeper_dev=os.getenv('DEV_DEEPER')=='1'
lower_dev=os.getenv('DEV_LOWER')=='1'
coverage=os.getenv('DEV_COVERAGE')=='1'
assert not coverage or (wide==11 and not deeper_dev)
assert not lower_dev or (wide==11 and not deeper_dev)
assert not deeper_dev or wide==11
assert not measured or diagonal
assert not diagonal or carry_dev
assert sum((milk_dev,jaw_dev,depth_dev,carry_dev))<=1
out=data/('dev_controls/depth01' if depth_dev else 'dev_controls/milk_out01' if milk_dev else 'jaw_dev01' if jaw_dev else 'fleet36_v01')
src=data/'transfer_dev01'
matched=os.getenv('DEV_MATCHED_BASE')=='1'
improved=os.getenv('DEV_MATCHED_ROUTE')=='1'
fixed_station=os.getenv('DEV_FIXED_STATION')=='1'
assert not fixed_station or (matched and not os.getenv('DEV_PREP_CONTROL'))
assert not improved or matched
if matched:
    assert not any((carry_dev,jaw_dev,milk_dev,depth_dev))
    out=data/'dev_controls/matched_base03'
    if improved:
        out=data/'dev_controls/matched_route01'
    if fixed_station:
        out=out.parent/('fixed_route01' if improved else 'fixed_base01')
if carry_dev:
    out=data/'dev_controls'/('carry_wide11' if wide==11 else 'carry_wide01' if wide else 'carry_measured01' if measured else 'carry_diag01' if diagonal else 'carry_out01')
    if deeper_dev:
        out=data/'dev_controls'/'carry_deeper02'
    if lower_dev:
        out=data/'dev_controls'/'carry_lower01'
    if coverage:
        out=data/'dev_controls'/('carry_lowcoverage01' if lower_dev else 'carry_coverage01')


def plan():
    assert sha(src/'protocol.json')=='d284830755b3c263ece413c392aa30ee8db699831ca622bc45e02c32b41099fa'
    assert sha(data/'fanta_retreat02/results.json')=='94e4368698e9307087be1228244b9a8806487160ec3c29f4ba232d32b15dc56f'
    assert sha(data/'lime_transfer01/results.json')=='9805b24426b09755f6cefbc47993085c12f4ffd01d92058bb52593d2668da8a1'
    p=json.loads((src/'protocol.json').read_bytes())
    assert p['checkpoint']==sha(data/'train_dwell01/best.pt')
    assert p['frontend']==sha(data/'rgbd_front01/model.json')
    assert sha(here/'lateral_rgbd.py')=='4c5d80be779a223188559feecc6687851fa8b8406145fa857aed4a082ba32a16'
    assert hashlib.sha256(retreat_profile().tobytes()).hexdigest()=='f286f837cde505920f3656e4989914338268573884e244659afd80939e29b3b8'
    if jaw_dev:
        from paired_holdout import jaw_dev_plan
        jobs=jaw_dev_plan(data)
        p.update(development_only=True,open_before_first_close=0.793408989906311,
                 run_ids=list(range(0,10,2)),baseline='repair_fresh01')
        assert [j['id'] for j in jobs if j['sku']=='FantaSaborNaranja2L']==p['run_ids']
    else:
        jobs=repair_plan(data)
        if matched:
            from next_plan import paired_rows
            jobs=paired_rows(data)
            if fixed_station:
                from paired_station import references
                source=out.parent/'matched_base03'
                p.update(station_refs=references(source,jobs),station_code=sha(here/'paired_station.py'),
                         station_source=sha(source/'results.json'))
            p.update(development_only=True,matched_plan=sha(here/'next_plan.py'),
                     reserved_seeds=[2026160000+i for i in range(180)])
            if improved:
                from matched_route import route
                routes=[route(j['sku']) for j in jobs]
                assert [routes.count(k) for k in ('jaw','depth','lower','wide','unchanged')]==[5,5,10,5,155]
                p.update(routes=routes,routing=sha(here/'matched_route.py'),open_before_first_close=0.793408989906311,
                         depth=sha(here/'depth_brake.py'),outward=sha(here/'outward_lift.py'),lower_m=.008,wide=11)
        assert len(jobs)==len({j['seed'] for j in jobs})==180
        assert sum(j['training_sku'] for j in jobs)==40
        assert all((j['sku']=='FantaSaborNaranja2L')==(j['id']%36==14) and
                   (j['sku']=='SparklingLime')==(j['id']%36==3) for j in jobs)
    assert p['conditions']==['transfer_nominal','transfer_double']
    for c in p['conditions']:
        assert sha(src/c/'lift.npy')==p['lift']
    if carry_dev:
        from outward_lift import screen
        baseline=data/'fleet36_v01'
        assert sha(baseline/'protocol.json')=='0fc7daeda6c9250fe2e7cb00902477e555c622eff9890b1958d4956ec1659e5e'
        assert json.loads((baseline/'protocol.json').read_bytes())['rows']==jobs
        ids=[19,55,91,116,127,146,163] if diagonal else [116,146]
        if coverage:
            prior=data/'dev_controls'/('carry_lower01' if lower_dev else 'carry_wide11')
            digest=sha(prior/'results.json')
            if lower_dev:
                assert sha(prior/'protocol.json')=='fa9c52a7304b4bd766c3e2e4a30910ee4fef52dec9e116eef5ad37cc5aeb670e'
                assert (root/'carry_lower01.log').read_text().splitlines()[-1]=='finished '+digest
            else:
                assert digest=='3b048e074bb9e045c2a2acc03c9f032da9cb25cde89b22e6744fc22dc3c7d906'
            old=json.loads((prior/'protocol.json').read_bytes())
            assert old['rows']==jobs and old['run_ids']==ids and old['wide']==11
            assert old['checkpoint']==p['checkpoint'] and old['frontend']==p['frontend']
            assert old.get('lower_m',0)==(.008 if lower_dev else 0) and not old.get('deeper_m')
            ids=[i for i,j in enumerate(jobs) if j['sku'] in ('CherrySodaCan','PepsiPETProxy','MilkCoffeeCan') and i not in ids]
            assert ids==[2,8,38,44,74,80,110,152]
            p.update(coverage_of=digest)
        assert all(jobs[i]['sku']=={8:'CherrySodaCan',2:'PepsiPETProxy',19:'MilkCoffeeCan'}[i%36] for i in ids)
        for i in ids:
            screen(root,baseline,i,diagonal=diagonal,measured=measured,wide=wide)
        if wide:
            p.update(wide=wide)
        if deeper_dev:
            p.update(deeper_m=.004)
        if lower_dev:
            p.update(lower_m=.008)
        p.update(development_only=True,run_ids=ids,baseline=baseline.name,diagonal=diagonal,measured=measured,
                 outward=sha(here/'outward_lift.py'),
                 baseline_results={c:[sha(baseline/c/'lift8'/f'{i:03}'/'result.json') for i in ids]
                                   for c in p['conditions']})
    if depth_dev:
        baseline=data/'fleet36_v01'
        assert sha(baseline/'protocol.json')=='0fc7daeda6c9250fe2e7cb00902477e555c622eff9890b1958d4956ec1659e5e'
        assert json.loads((baseline/'protocol.json').read_bytes())['rows']==jobs
        ids=[1,37,73,109]
        assert all(jobs[i]['sku']=='SpritePETProxy' for i in ids)
        p.update(development_only=True,run_ids=ids,baseline=baseline.name,
                 depth=sha(here/'depth_brake.py'),
                 baseline_results={c:[sha(baseline/c/'lift8'/f'{i:03}'/'result.json') for i in ids]
                                   for c in p['conditions']})
    if milk_dev:
        from outward_lift import screen
        baseline=data/'fleet36_v01'
        assert sha(baseline/'protocol.json')=='0fc7daeda6c9250fe2e7cb00902477e555c622eff9890b1958d4956ec1659e5e'
        assert json.loads((baseline/'protocol.json').read_bytes())['rows']==jobs
        hashes=[sha(baseline/c/'lift8/019/result.json') for c in p['conditions']]
        assert hashes==['3f937bf54c3bb9e4c1a4e4ecb0ede758046a5bb69607fe2f4ddff3797e1fdc2d',
                        'a76caa3944dbe11f7a674380d2c12ca66aa85418b26972e0455bafc262391c0d']
        screen(root,baseline)
        p.update(development_only=True,run_ids=[19],baseline=baseline.name,
                 baseline_results=hashes,outward=sha(here/'outward_lift.py'))
    return dict(p,rows=jobs,worker=sha(worker),driver=sha(here/'paired_holdout.py'),
                lateral=sha(here/'lateral_rgbd.py'),lift_steps=48,steps_by_id=[48 if j['sku']=='FantaSaborNaranja2L' else 8 for j in jobs],
                seat=sha(here/'seat88.py'),launcher=sha(here/'repair_fresh.py'))


def verify_deeper(original,folder):
    from outward_lift import deeper
    from lift_path import kinematics
    fk=kinematics(root)[0]
    old,new=[list(map(json.loads,(d/'trace.jsonl').read_text().splitlines())) for d in (original,folder)]
    assert len(new)>96 and new[:96]==old[:96]
    with np.load(original/'post_step.npz') as a,np.load(folder/'post_step.npz') as b:
        np.testing.assert_array_equal(a['after'][:182],b['after'][:182])
    q=np.array(new[95]['limited'])
    velocity=(q-new[94]['limited'])*20
    for i,row in enumerate(new[96:112],96):
        if row['held'] or row['attached']:
            break
        assert row['step']==i and row['raw']==old[i]['raw'] and row['jaw']==row['raw'][7]
        raw=np.array(row['raw'][:7])
        goal=deeper(fk,raw,i,lower=lower_dev)
        u=min((i-95)/9,1.)
        delta=np.array([0,0,-.008] if lower_dev else [.004,0,0])
        np.testing.assert_allclose(fk(goal)[0]-fk(raw)[0],delta*u*u*(3-2*u),atol=1e-6,rtol=0)
        velocity=np.clip(np.clip((goal-q)*20,-.9,.9),velocity-.125,velocity+.125)
        q=q+velocity/20
        np.testing.assert_allclose(row['limited'],q,atol=1e-6,rtol=0)


def prior_pair(c,p):
    prior=out.parent/'carry_deeper01'
    assert sha(prior/'protocol.json')=='42bfdace28f5d649d5b58c87302ed5a4c6f8d1c5785576b912c9acf49bc9edb1'
    old=json.loads((prior/'protocol.json').read_bytes())
    previous=root/'code.57wSXDaV/dev_pair_worker.py'
    assert previous.read_bytes().replace(b'carry_deeper01',b'carry_deeper02')==worker.read_bytes()
    assert old==dict(p,launcher=sha(root/'code.57wSXDaV/repair_fresh.py'),worker=sha(previous))
    folder=prior/c/'lift8/019'
    assert sha(folder/'result.json')=={
        'transfer_nominal':'653ba024a39893fd12bc8db9656324bcbf1a9d3f560f9aba30be0768cdd21c44',
        'transfer_double':'a76caa3944dbe11f7a674380d2c12ca66aa85418b26972e0455bafc262391c0d'}[c]
    return folder


def import_source(c,protocol):
    folder=data/'dev_controls/matched_base01'
    assert sha(folder/'protocol.json')=='16b18a5c9a98e72651adc0299e91743a9dd45cf15e718706148472315de7254e'
    old=json.loads((folder/'protocol.json').read_bytes())
    assert all(protocol[k]==v for k,v in old.items() if k not in ('worker','launcher','seat','matched_plan'))
    srcdir=folder/c
    files=sorted(srcdir.glob("lift8/00[012]/**/*"))
    assert not any(x.is_symlink() for x in files)
    digest=hashlib.sha256(b''.join(hashlib.sha256(f.read_bytes()).digest() for f in files if f.is_file())).hexdigest()
    assert digest=={'transfer_double':'523fb437e523964ef95927442d7e56730fa5c18f6ea993abe2bb6d0df65db4f5',
                    'transfer_nominal':'7a2fe4690b93b58dbdc5eff8b332681b7edc38cd9c2c09bbb1eb6652a280011e'}[c]
    assert not (srcdir/'lift8/003/result.json').exists() and 'seat88.py' in (srcdir/'003.log').read_text()
    return srcdir


def lane(gpu):
    c=p['conditions'][gpu-1]
    dest=out/c
    dest.mkdir()
    for name in ('tmp','cache','lift8'):
        (dest/name).mkdir()
    shutil.copyfile(src/c/'lift.npy',dest/'lift.npy')
    np.save(dest/'retreat.npy',retreat_profile())
    records=[]
    imported=import_source(c,p) if matched and not improved and not fixed_station else None
    for j in p['rows']:
        i=j['id']
        if (jaw_dev or milk_dev or depth_dev or carry_dev or os.getenv('DEV_ORANGE_CONTACT')=='1') and i not in p['run_ids']:
            continue
        on=str(int(j['sku']=='FantaSaborNaranja2L'))
        env=dict(os.environ, DEV_FRESH_PAIR='1', DEV_TRAIN_DWELL_SHA=p['checkpoint'],DEV_DWELL='8',DEV_RESUME_CHUNKS='1',
                 TMPDIR=str(dest/'tmp'),XDG_CACHE_HOME=str(dest/'cache'),CUDA_CACHE_PATH=str(dest/'cache'),
                 DEV_RGBD='1',DEV_EARLY='1',DEV_POST_STATE='1',DEV_SETTLE='1',DEV_WIDE=str(gpu-1),
                 CUDA_DEVICE_ORDER='PCI_BUS_ID',DEV_BRAKE='1',DEV_TERMINAL='1',DEV_COMBINED='1',
                 DEV_LATCH='0',DEV_RETIME='0',DEV_LIME_SEAT=str(int(j['sku']=='SparklingLime')),DEV_FANTA_PREFIX=on,
                 DEV_LATERAL=on,DEV_LAT_FULL=on,DEV_LAT_EXTEND=on,DEV_RETREAT=on)
        assert not sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip()
        folder=dest/'lift8'/f'{i:03}'
        if imported and i<3:
            prior_dir=imported/'lift8'/folder.name
            shutil.copytree(prior_dir,folder)
            shutil.copyfile(imported/f'{i:03}.log',dest/f'{i:03}.log')
            for file in prior_dir.rglob('*'):
                if file.is_file():
                    assert sha(file)==sha(folder/file.relative_to(prior_dir))
            print('imported',c,i,sha(folder/'result.json'),flush=True)
        elif deeper_dev and i==19:
            source=prior_pair(c,p)
            assert not any(x.is_symlink() for x in source.rglob('*'))
            shutil.copytree(source,folder)
            for x in source.rglob('*'):
                if x.is_file():
                    assert sha(x)==sha(folder/x.relative_to(source))
            (dest/'import.json').write_text(json.dumps(dict(source=str(source),protocol=sha(source.parents[2]/'protocol.json'))))
        else:
            with (dest/f'{i:03}.log').open('xb') as log:
                sp.run([sys.executable,'-B',worker,str(i),data,str(gpu),'lift8',c],env=env,stdout=log,
                       stderr=sp.STDOUT,check=True,timeout=900,pass_fds=(lock.fileno(),))
        if depth_dev or carry_dev:
            original=data/p['baseline']/c/'lift8'/f'{i:03}'
            assert sha(original/'result.json')==p['baseline_results'][c][p['run_ids'].index(i)]
            for name in ('station.json','alignment.json','start.json'):
                assert sha(original/name)==sha(folder/name)
            with np.load(original/'initial.npz') as a,np.load(folder/'initial.npz') as b:
                for k in ('head_rgb','head_depth_raw_mm','head_cam2world_gl','head_intrinsic_cv'):
                    np.testing.assert_array_equal(a[k],b[k])
        if milk_dev or carry_dev:
            original=data/p['baseline']/c/'lift8'/f'{i:03}'
            for name in ('station.json','alignment.json','start.json'):
                assert sha(original/name)==sha(folder/name)
            with np.load(original/'movie.npz') as a,np.load(folder/'movie.npz') as b:
                tr=list(map(json.loads,(original/'trace.jsonl').read_text().splitlines()))
                end=94+next(r['step'] for r in tr if r['attached'])
                if deeper_dev or lower_dev:
                    verify_deeper(original,folder)
                    end=86+96
                for k in ('action','state','held','clearance'):
                    np.testing.assert_array_equal(a[k][:end],b[k][:end])
        r=review(folder,j)
        if fixed_station:
            from paired_station import verify_readback
            verify_readback(folder,p['station_refs'],j)
        if os.getenv('DEV_ORANGE_CONTACT')=='1':
            from orange_control import compare
            r['identical_steps']=compare(base/c/'lift8'/folder.name,folder,j,prior[c][i])
        elif improved:
            from matched_route import compare
            r['identical_steps']=compare(base/c/'lift8'/folder.name,folder,j,prior[c][i])
        f=folder/'mask_audit.jsonl'
        samples=[json.loads(s) for s in f.read_text().splitlines()] if f.exists() else []
        assert samples or not r['handoff']
        r.update(mask_steps=len(samples),mask_misses=sum(s['hit']==0 for s in samples))
        offset_review(folder,j,gpu,r)
        print(c,i,r['handoff'],r['reason'],flush=True)
        records.append(r)
    return records


if __name__=='__main__':
    if os.getenv('DEV_ORANGE_CONTACT')=='1':
        raise RuntimeError('use orange_control.py')
    if sys.argv[1:]==['--check']:
        rows=plan()['rows']
        print(len(rows),rows[0],rows[-1])
        sys.exit()
    assert sys.argv[1:]==['--run']
    lock=open(root/'collect.lock','a')
    end=time.monotonic()+7200
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic()>=end:raise TimeoutError('collect.lock')
            time.sleep(4)
    p=plan()
    if improved:
        base=out.parent/('fixed_base01' if fixed_station else 'matched_base03')
        protocol=json.loads((base/'protocol.json').read_bytes())
        assert protocol['worker']==sha(worker) and protocol['launcher']==sha(here/'repair_fresh.py')
        assert all(p[k]==v for k,v in protocol.items() if k not in ('launcher','worker'))
        p['baseline_results']=sha(base/'results.json')
        assert (root/(base.name+'.log')).read_text().splitlines()[-1]=='finished '+p['baseline_results']
        prior=json.loads((base/'results.json').read_bytes())
        assert all([r['seed'] for r in prior[c]]==[j['seed'] for j in p['rows']] for c in p['conditions'])
    assert shutil.disk_usage(data).free>55*2**30
    out.mkdir(parents=True)
    (out/'protocol.json').write_text(json.dumps(p))
    with cf.ThreadPoolExecutor(2) as pool:
        records=dict(zip(p['conditions'],pool.map(lane,(1,2))))
    (out/'results.json').write_text(json.dumps(records,allow_nan=False))
    print('finished',sha(out/'results.json'))
