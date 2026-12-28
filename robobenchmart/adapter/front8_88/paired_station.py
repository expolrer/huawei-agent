"""Pin the nominal development station before replaying either offset."""
import hashlib
import json
import math


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def references(base,jobs,*,partial=False):
    assert digest(base/'protocol.json')=='821cef2b4703617b447e48d77f51780da10637f5f7c5083ec44e8fedcfd18870'
    p=json.loads((base/'protocol.json').read_bytes())
    assert p['development_only'] and p['rows']==jobs and len(jobs)==180
    if not partial:
        report=json.loads((base/'results.json').read_bytes())
        assert (base.parents[2]/'matched_base03.log').read_text().splitlines()[-1]=='finished '+digest(base/'results.json')
        for c in p['conditions']:
            assert len(report[c])==180
    refs={}
    for i,j in enumerate(jobs):
        assert j['id']==i and j['seed']==2026150000+i
        ds=[base/c/'lift8'/f'{i:03}' for c in p['conditions']]
        if partial and not all((d/'result.json').is_file() for d in ds):
            continue
        locks=[]
        for c,d in zip(p['conditions'],ds):
            station=json.loads((d/'station.json').read_bytes())
            assert station['job']==j
            if not partial:
                record=report[c][i]
                assert (record['id'],record['seed'],record['sku'])==(i,j['seed'],j['sku'])
                for name in ('station.json','result.json','post_step.npz','movie.npz'):
                    assert digest(d/name)==record['hashes'][name]
            locks.append(station)
        a,b=locks
        assert a['errors']==b['errors']
        for k in ('arm_reference_rad','locked_joints','trace_sha256'):
            assert a['lock'][k]==b['lock'][k]
        refs[str(i)]=dict(job=j,errors=a['errors'],trace=a['lock']['trace_sha256'],
                          lifts=[s['lock']['lift_reference_m'] for s in locks])
    return refs


def fixed_lift(refs,job,errors,profile,wide):
    r=refs[str(job['id'])]
    if (job!=r['job'] or list(errors)!=r['errors'] or profile['trace_sha256']!=r['trace']
            or profile['lift_m']!=r['lifts'][int(wide)] or not all(map(math.isfinite,r['lifts']))):
        raise ValueError('station does not reproduce frozen offset condition')
    return r['lifts'][0]


def verify_readback(folder,refs,job):
    import numpy as np
    st=json.loads((folder/'station.json').read_bytes())
    r=refs[str(job['id'])]
    assert st['job']==job==r['job'] and st['errors']==r['errors']
    assert st['lock']['trace_sha256']==r['trace']
    expected=r['lifts'][0]
    assert st['lock']['lift_reference_m']==expected
    with np.load(folder/'post_step.npz') as z:
        lift=np.r_[z['before'][2],z['after'][:,10]].astype(float)
    assert len(lift)>=87 and np.isfinite(lift).all()
    error=float(abs(lift-expected).max())
    assert error<=.001
    return error
