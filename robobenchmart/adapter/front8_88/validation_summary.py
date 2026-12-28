"""Paired simulation diagnostics. Only the guarded result counts as handoff."""
import hashlib
import json
import numpy as np


def six(mask):
    return bool(len(mask)>=6 and np.lib.stride_tricks.sliding_window_view(mask,6).all(axis=1).any())


def summarize(out,rows,ids,modes=('c16','lift8')):
    trials=[]
    counts={}
    for i in ids:
        row=rows[i]
        assert row['split']=='val'
        for mode in modes:
            folder=out/mode/f'{i:03}'
            raw=(folder/'result.json').read_bytes()
            r=json.loads(raw)
            start=json.loads((folder/'start.json').read_bytes())
            assert start['actor']==row['actor'] and start['start']==86
            assert type(r['passed']) is bool and r.get('id',i)==i
            with np.load(folder/'movie.npz') as z:
                held=z['held'][86:]
                clearance=z['clearance'][86:]
                prefix=z['state'][:86]
                assert len(prefix)==86 and np.isfinite(prefix).all()
                assert held.dtype==bool and held.shape==clearance.shape and np.isfinite(clearance).all()
                if mode==modes[0]:
                    ref=prefix
                else:
                    np.testing.assert_allclose(prefix,ref,atol=1e-5,rtol=0)
            metrics=dict(held6=six(held),clear17mm6=six(held & (clearance>=.017)),handoff=r['passed'])
            assert not r['passed'] or all(metrics.values())
            trials.append(dict(id=i,sku=row['sku'],seed=row['seed'],mode=mode,
                               reason=r.get('reason'),sha256=hashlib.sha256(raw).hexdigest(),**metrics))
            group=counts.setdefault(mode,{}).setdefault(row['sku'],dict(n=0,held6=0,clear17mm6=0,handoff=0))
            group['n']+=1
            for key,value in metrics.items():
                group[key]+=int(value)
    return dict(split='val',mask='simulation_GT',counts=counts,trials=trials)
