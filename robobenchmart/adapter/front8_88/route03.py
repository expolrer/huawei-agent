"""Development only: full paired route03 regression on GPU1."""
from pathlib import Path
import hashlib, os, subprocess as sp, sys

root=Path.cwd()
src=root/'duo26.uKBVpqmr'
dst=Path(__file__).resolve().parent
assert __debug__ and dst.parent==root and dst.name.startswith('route03.')
assert not any(k.startswith('DEV_') for k in os.environ)
assert hashlib.sha256((src/'duff.sha256').read_bytes()).hexdigest()=='820e524bd750dd8ddd373e953b8dde05695e2ac7804481817864f563ea735f87'
sp.run(['sha256sum','--quiet','-c','duff.sha256'],cwd=src,check=True)
assert hashlib.sha256((root/'front400_v2/dev_controls/fixed_route02/results.json').read_bytes()).hexdigest()=='3d7ab616be40fdec1a587188fdbb997d0bdd575c432863444a5695ed699a76d4'
manifest=[]
for line in (src/'duff.sha256').read_text().splitlines():
    _,name=line.split()
    assert Path(name).name==name
    data=(src/name).read_bytes()
    if name in ('dev_pair_worker.py','duff_control.py'):
        s=data.decode().replace('paired_duo26','fixed_route03')
        if name=='dev_pair_worker.py':
            s=s.replace("fixed_station and not improved and not prep_control and mode=='lift8' and eid%36 in (22,25)", "fixed_station and improved and not prep_control and mode=='lift8'")
            s=s.replace("job['sku'] in ('DuffBeerCan','OrangeJuicePET') and eid in config['run_ids']", "eid in config['run_ids'] and config['development_only']")
            assert 'eid%36 in (22,25)' not in s
        else:
            s=s.replace("ids=[i for i in range(180) if i%36 in (22,25)]","ids=list(range(180))")
            s=s.replace(" if j['sku'] in ('DuffBeerCan','OrangeJuicePET')","")
            s=s.replace("not driver.improved and driver.out==base","driver.improved and driver.out.parent==base.parent")
            s=s.replace("dict(p,matched_plan=", "dict(baseline_fields(p),matched_plan=")
            s=s.replace("def compare(a,b,j,record):","""def baseline_fields(p):
    assert p['development_only'] and len(p['routes'])==180
    assert not set(p['reserved_seeds']).intersection(j['seed'] for j in p['rows'])
    return {k:v for k,v in p.items() if k not in ('routes','routing','open_before_first_close','depth','outward','lower_m','wide')}

def compare(a,b,j,record):
    if j['sku'] not in ('OrangeJuicePET','DuffBeerCan'):
        from matched_route import compare as original_compare
        return original_compare(a,b,j,record)
    assert p_route(j)=='unchanged'""")
            s=s.replace("    assert p_route(j)=='unchanged'","    from matched_route import route\n    assert route(j['sku'])=='unchanged'")
            s=s.replace("        driver.lock=lock","""        driver.lock=lock
        duo=root/'paired_duo26/results.json'
        assert (root/'duo26.uKBVpqmr/queue.log').read_text().splitlines()[-1]=='finished '+sha(duo)
        for rows in json.loads(duo.read_bytes()).values():
            assert len(rows)==10 and all(r['handoff'] and r['clear17mm6'] and r['held6'] for r in rows)""")
        compile(s,name,'exec')
        data=s.encode()
    file=dst/name
    if sys.argv[1]=='--check':
        with file.open('xb') as f:f.write(data)
    assert file.read_bytes()==data
    manifest.append(hashlib.sha256(data).hexdigest()+'  '+name+'\n')
m=dst/'duff.sha256'
if sys.argv[1]=='--check':
    with m.open('x') as f:f.writelines(manifest)
assert m.read_text()==''.join(manifest)
os.environ.update(DEV_MATCHED_BASE='1',DEV_FIXED_STATION='1',DEV_DUFF_ORIGIN='1',DEV_MATCHED_ROUTE='1',
    CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    PYTHONPATH='reference96/runs_96/visibleBandsCherrySodaCan96.NFP68eZl:reference96/recovery_full_shelf.Je35cnRJ',
    XDG_CACHE_HOME=str(root/'cache'),MS_ASSET_DIR=str(root/'reference96/sim_runtime_v01/ms_assets'),
    VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
os.execv(sys.executable,[sys.executable,'-B',str(dst/'duff_control.py'),sys.argv[1],hashlib.sha256(m.read_bytes()).hexdigest()])
