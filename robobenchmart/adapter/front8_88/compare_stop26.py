"""Frozen SKU routing and pre-intervention comparisons on the development split."""
import json
import numpy as np
from paired_holdout import sha


def route(sku):
    if sku=='FantaSaborNaranja2L':
        return 'jaw'
    if sku=='SpritePETProxy':
        return 'depth'
    if sku=='PepsiPETProxy':
        return 'wide'
    if sku in ('CherrySodaCan','MilkCoffeeCan'):
        return 'lower'
    return 'unchanged'


def compare(base,current,job,record):
    assert record['seed']==job['seed'] and record['sku']==job['sku'] and record['id']==job['id']
    for name,digest in record['hashes'].items():
        assert sha(base/name)==digest, name
    for name in ('station.json','alignment.json','start.json','variation.json'):
        assert (base/name).exists()==(current/name).exists(), name
        if (base/name).exists():
            assert sha(base/name)==sha(current/name), name
    if not (base/'start.json').exists():
        assert not record['handoff'] and not json.loads((current/'result.json').read_bytes())['passed']
        return 0
    with np.load(base/'initial.npz') as a,np.load(current/'initial.npz') as b:
        for key in ('head_rgb','head_depth_raw_mm','head_cam2world_gl','head_intrinsic_cv'):
            np.testing.assert_array_equal(a[key],b[key])
    kind=route(job['sku'])
    with np.load(base/'movie.npz') as a,np.load(current/'movie.npz') as b:
        n={'jaw':86,'depth':86,'lower':182,'wide':182,'unchanged':len(a['action'])}[kind]
        if kind=='wide':
            trace=map(json.loads,(base/'trace.jsonl').read_text().splitlines())
            n=next((94+r['step'] for r in trace if r['attached']),len(a['action']))
        if kind=='unchanged':
            assert len(b['action'])==n
            result=json.loads((base/'result.json').read_bytes())
            if not result['passed'] and len(a['held'])==n-1:
                assert n>0 and not record['handoff'] and result['reason'].startswith('unexpected physical contact')
                assert result==json.loads((current/'result.json').read_bytes())
                for key in ('action','state','held','clearance'):
                    assert len(a[key])==(n if key in ('action','state') else n-1)
                    np.testing.assert_array_equal(a[key],b[key])
                with np.load(base/'post_step.npz') as x,np.load(current/'post_step.npz') as y:
                    assert len(x['after'])==n-1
                    np.testing.assert_array_equal(x['after'],y['after'])
                n-=1
        for key in ('action','state','held','clearance'):
            assert min(len(a[key]),len(b[key]))>=n
            np.testing.assert_array_equal(a[key][:n],b[key][:n])
    with np.load(base/'post_step.npz') as a,np.load(current/'post_step.npz') as b:
        np.testing.assert_array_equal(a['before'],b['before'])
        np.testing.assert_array_equal(a['after'][:n],b['after'][:n])
    return n
