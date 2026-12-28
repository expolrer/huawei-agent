"""Resume the two interrupted simulation lanes without modifying the originals."""
from pathlib import Path
import concurrent.futures as cf
import fcntl, hashlib, json, os, shutil, subprocess as sp, sys, time

root = Path.cwd()
code = Path(__file__).resolve().parent
src = root/'fixed02.XzOKnR59'
controls = root/'front400_v2/dev_controls'
old = controls/'fixed_route01'
base = controls/'fixed_base01'
out = controls/'fixed_route02'
limits = {'transfer_nominal':65, 'transfer_double':60}
assert __debug__ and root == Path('/work/operator/workspace/dexgraspvla_front8_v01') and code.parent == root


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check():
    for path, digest in [
        (src/'fixed.sha256','b64a92bda02f5eee878116c4cd9c1f308ca6d1fa64025c0fa37bc0fe66699c84'),
        (root/'fixed_route01.log','c80c2417f608c6d21be31ff77de01c68ecfc51cf0ca9fec04c4aab65e4e23734'),
        (root/'fixed_follow02.log','07174cb1cbff509d0276d8fec9350e1989137ee1e0d298a0808f81e2515731c1'),
        (old/'protocol.json','d8db3f7ca4a1cc095213cd79f9d0e0410137ff1ac7f5695ed655fec0c3ee072f'),
        (base/'results.json','0abaff7c0cc5f6bd2fb52a2fde7b82020d00943d2fcdec5a88cfc18fe05df2c4'),
        (base/'protocol.json','76b16d6783dc8271f5ab953e89f5e18ed9ae56b5721aa18f892f0d3f141be8f6')]:
        assert sha(path)==digest, path
    sp.run(['sha256sum','--quiet','-c','fixed.sha256'],cwd=src,check=True)
    for c,n in limits.items():
        folder=old/c/'lift8'
        assert sorted(x.name for x in folder.iterdir())==[f'{i:03}' for i in range(n+1)]
        assert sorted(x.parent.name for x in folder.glob('*/result.json'))==[f'{i:03}' for i in range(n)]
        assert (old/c/f'{n:03}.log').is_file()
    assert (root/'fixed_base01.log').read_text().splitlines()[-1]=='finished '+sha(base/'results.json')


def freeze():
    plan=root/'cherry02.g6eUs9cN/next_plan.py'
    assert sha(plan)=='1a3fe1fd6ba35118046764b4213e48dc3f33585359779939c87b3505f255bca9'
    for line in (src/'fixed.sha256').read_text().splitlines():
        _,name=line.split()
        assert Path(name).name==name
        if name!='audit_offset_pairs.py':
            shutil.copyfile(src/name,code/name)
    def replace(name,a,b,count=1):
        path=code/name
        raw=path.read_text()
        assert raw.count(a)==count,(name,a)
        path.write_text(raw.replace(a,b))
    shutil.copyfile(plan,code/'next_plan.py')
    replace('next_plan.py',"'fixed_route01',","'fixed_route01','fixed_route02',")
    replace('next_plan.py','hashlib.sha256(Path(__file__).read_bytes()).hexdigest()',repr(sha(plan)))
    replace('dev_pair_worker.py','fixed_route01','fixed_route02',2)
    replace('repair_fresh.py','fixed_route01','fixed_route02')
    replace('repair_fresh.py','if imported and i<3:', '''if i < resume_limits[c]:
            source=resume_old/c/'lift8'/folder.name
            assert not source.is_symlink() and not any(x.is_symlink() for x in source.rglob('*'))
            shutil.copytree(source,folder)
            for x in source.rglob('*'):
                if x.is_file():
                    assert sha(x)==sha(folder/x.relative_to(source))
            logname=f'{i:03}.log'
            shutil.copyfile(resume_old/c/logname,dest/logname)
            assert sha(resume_old/c/logname)==sha(dest/logname)
        elif imported and i<3:''')
    shutil.copyfile(src/'audit_offset_pairs.py',code/'audit_offset_pairs.py')
    replace('audit_offset_pairs.py','fixed_route01','fixed_route02')
    for name in ('repair_fresh.py','dev_pair_worker.py'):
        replace('audit_offset_pairs.py',sha(src/name),sha(code/name))
    with (code/'resume.sha256').open('x') as f:
        for path in sorted(code.iterdir()):
            if path.name!='resume.sha256':
                print(sha(path),path.name,sep='  ',file=f)
    print(sha(code/'resume.sha256'))


def prepare():
    check()
    assert not out.exists() and sha(code/'resume.sha256')==sys.argv[2]
    sp.run(['sha256sum','--quiet','-c','resume.sha256'],cwd=code,check=True)
    import repair_fresh as d
    assert d.improved and d.fixed_station and d.out==out and d.worker==code/'dev_pair_worker.py'
    d.p=d.plan()
    d.p['baseline_results']=sha(base/'results.json')
    original=json.loads((old/'protocol.json').read_bytes())
    for k,name in [('worker','dev_pair_worker.py'),('launcher','repair_fresh.py'),('matched_plan','next_plan.py')]:
        assert original[k]==sha(src/name)
        original[k]=sha(code/name)
    assert original==d.p
    d.base=base
    d.prior=json.loads((base/'results.json').read_bytes())
    d.resume_old,d.resume_limits=old,limits
    assert all([x['seed'] for x in rows]==list(range(2026150000,2026150180)) for rows in d.prior.values())
    assert shutil.disk_usage(root).free>65*2**30
    return d


if __name__=='__main__':
    check()
    if sys.argv[1]=='freeze':
        freeze()
        sys.exit()
    assert not any(k.startswith('DEV_') for k in os.environ)
    os.environ.update(DEV_MATCHED_BASE='1',DEV_FIXED_STATION='1',DEV_MATCHED_ROUTE='1',
        CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        PYTHONPATH='reference96/runs_96/visibleBandsCherrySodaCan96.NFP68eZl:reference96/recovery_full_shelf.Je35cnRJ',
        XDG_CACHE_HOME=str(root/'cache'),MS_ASSET_DIR=str(root/'reference96/sim_runtime_v01/ms_assets'),
        VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    sys.path.extend(os.environ['PYTHONPATH'].split(':'))
    prepare()
    print('validated source, interrupted prefixes and full plan',flush=True)
    if sys.argv[1]=='check':
        sys.exit()
    assert sys.argv[1]=='run'
    until=time.monotonic()+7200
    with (root/'collect.lock').open('a') as lock:
        while True:
            if time.monotonic()>=until:
                raise TimeoutError('diagnostics or project lock')
            if not any(Path('/proc',str(i)).exists() for i in (2010549,2326383,2034544,2395172)):
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    pass
            time.sleep(5)
        d=prepare()
        d.lock=lock
        assert not sp.check_output(['nvidia-smi','-i','1,2','--query-compute-apps=pid','--format=csv,noheader']).strip()
        out.mkdir()
        (out/'protocol.json').write_text(json.dumps(d.p))
        (out/'resume.json').write_text(json.dumps(dict(source=sha(old/'protocol.json'),prefix=limits,code=sys.argv[2])))
        with cf.ThreadPoolExecutor(2) as pool:
            records=dict(zip(d.p['conditions'],pool.map(d.lane,(1,2))))
        for rows in records.values():
            assert [x['seed'] for x in rows]==list(range(2026150000,2026150180))
        result=out/'results.json'
        result.write_text(json.dumps(records,allow_nan=False))
        digest=sha(result)
        sp.run([sys.executable,'-B',code/'audit_offset_pairs.py','--fixed-route'],
               env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True,timeout=1800)
        assert sha(result)==digest
        print('finished',digest)
