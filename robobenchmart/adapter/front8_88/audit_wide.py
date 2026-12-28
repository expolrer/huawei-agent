"""Compare a fixed development offset sweep to its matched robot preparation."""
import csv
import hashlib
import json
import numpy as np
from validation_summary import six


def review(root,i,scale=2):
    base=root/'front400_v2'
    name=f'{i:03}'
    old=base/'dev_settle01/lift8'/name
    d=base/('dev_wide01' if scale==2 else 'dev_settle01')/'lift8'/name
    row=list(csv.DictReader((base/'planned.csv').open()))[i]
    assert row['split']=='val' and scale in (1,2)
    seed=int(row['seed'])
    variation=np.random.default_rng(seed).uniform(-1,1,2)*[.006,.002]*scale
    if scale==2:
        offset=json.loads((d/'variation.json').read_bytes())
        assert offset['seed']==seed and offset['offset_m']==variation.tolist()
    result=json.loads((d/'result.json').read_bytes())
    assert type(result['passed']) is bool and result.get('id',i)==i
    item=dict(id=i,sku=row['sku'],seed=seed,offset_m=variation.tolist(),passed=result['passed'],
              reason=result.get('reason'),held6=False,clear17mm6=False,
              result_sha=hashlib.sha256((d/'result.json').read_bytes()).hexdigest())
    if (d/'station.json').exists():
        station,prior=[json.loads((folder/'station.json').read_bytes()) for folder in (d,old)]
        # The measured bottom after settling is used for the height correction.
        for field in ('lift_reference_m','max_readback_errors'):
            current=station['lock'].pop(field)
            previous=prior['lock'].pop(field)
            if field=='lift_reference_m':
                assert abs(current-previous)<=1e-5
            else:
                assert (current['joint_max_abs']<=1e-5 and current['base_translation_m']<=1e-5
                        and current['base_rotation_deg']<=.001)
        assert station==prior
    else:
        assert not result['passed'] and result['reason']=='stock unstable before approach'
        return item
    if scale==2 and (d/'alignment.json').exists():
        align=json.loads((d/'alignment.json').read_bytes())
        assert align['variation_m']==variation.tolist()
        item['alignment_mm']=float(1000*np.linalg.norm(align['delta_m']))
        assert np.isfinite(item['alignment_mm'])
        assert (item['alignment_mm']>=14)==(item['reason']=='relative station outside 14 mm')
    if (d/'start.json').exists():
        start=json.loads((d/'start.json').read_bytes())
        assert start['actor']==row['actor'] and start['start']==86 and start['end']==265
        if scale==2:
            assert item['alignment_mm']<14
    if not (d/'movie.npz').exists():
        assert not result['passed']
        return item
    with np.load(d/'movie.npz') as m,np.load(old/'movie.npz') as ref:
        n=min(86,len(m['state']))
        np.testing.assert_array_equal(m['action'][:n],ref['action'][:n])
        np.testing.assert_allclose(m['state'][:n],ref['state'][:n],atol=1e-5,rtol=0)
        held=m['held'][86:]
        clearance=m['clearance'][86:]
        assert held.dtype==bool and held.shape==clearance.shape and np.isfinite(clearance).all()
        item.update(held6=six(held),clear17mm6=six(held & (clearance>=.017)))
        if result['passed']:
            assert n==86 and held[-6:].all() and clearance[-6:].min()>=.017
            assert start['start_error']<=.5
            with np.load(d/'post_step.npz') as z,np.load(old/'post_step.npz') as prior:
                after=z['after']
                assert len(after)==len(m['state']) and np.isfinite(after).all()
                np.testing.assert_allclose(after[:86],prior['after'][:86],atol=1e-5,rtol=0)
                np.testing.assert_allclose(after[:-1,:8],m['state'][1:],atol=1e-6,rtol=0)
            with np.load(root/'episode-000-agl3qvy9/ep_000.npz') as z:
                goal=z['state'][264:266,:7].astype(float)
            q=after[-3:,:7].astype(float)
            assert np.max(abs(np.diff(q,axis=0)))<=np.max(abs(np.diff(goal,axis=0)))
            assert np.rad2deg(abs(q[-2:]-goal[-1])).max()<=.5
            masks=[json.loads(s) for s in (d/'mask_audit.jsonl').read_text().splitlines()]
            assert masks and all(r['pred']>0 and r['hit']>0 for r in masks)
            item.update(error_deg=float(np.rad2deg(abs(q[-1]-goal[-1])).max()),
                        clearance_mm=float(clearance[-6:].min()*1000))
    return item
