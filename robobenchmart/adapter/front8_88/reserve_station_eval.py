"""Pre-register paired transfer trials without selecting or executing a controller."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def perturbation(seed):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-1, 1, 2) * [.006, .002]
    bias = np.random.default_rng(881000).uniform(-1, 1, 4) * [.015, .012, np.deg2rad(1), .008]
    errors = bias + rng.uniform(-1, 1, 4) * [.001, .001, np.deg2rad(.05), .001]
    return xy, errors


def reserve(data):
    base = data/'dev_controls/fixed_base01'
    raw = (base/'protocol.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != '76b16d6783dc8271f5ab953e89f5e18ed9ae56b5721aa18f892f0d3f141be8f6':
        raise ValueError('unrecognized development reference')
    p = json.loads(raw)
    ids = p['reserved_seeds']
    if ids != list(range(2026160000, 2026160180)) or len(p['rows']) != 180:
        raise ValueError('different reservation')
    with (data/'planned.csv').open() as stream:
        planned = list(csv.DictReader(stream))
    used = {int(r['seed']) for r in planned}
    for f in data.rglob('protocol.json'):
        protocol = json.loads(f.read_bytes())
        for r in protocol.get('rows', []):
            if isinstance(r, dict) and 'seed' in r:
                used.add(int(r['seed']))
    if len(planned)!=400 or used.intersection(ids):
        raise ValueError('test leakage or incomplete training plan')
    rows = []
    for i, job in enumerate(p['rows']):
        station = p['station_refs'][str(i)]
        xy, errors = perturbation(job['seed'])
        if (station['job']!=job or job['id']!=i or job['row']!=1
                or job['seed']!=2026150000+i or job['split']!='transfer_dev'
                or (job['level']-2)*12+job['column']-1!=i%36):
            raise ValueError('wrong development station')
        np.testing.assert_array_equal(station['errors'], errors)
        for scale, name in enumerate(('transfer_nominal','transfer_double'), 1):
            folder=base/name/'lift8'/f'{i:03}'
            align=json.loads((folder/'alignment.json').read_bytes())
            np.testing.assert_array_equal(align['variation_m'], scale*xy)
            st=json.loads((folder/'station.json').read_bytes())
            if (st['job']!=job or st['errors']!=station['errors']
                    or st['lock']['trace_sha256']!=station['trace']
                    or st['lock']['lift_reference_m']!=station['lifts'][0]):
                raise ValueError('unmatched development reference')
        offset, bias = perturbation(ids[i])
        rows.append(dict(job=dict(job, seed=ids[i], split='transfer_test'),
                         trace=station['trace'], errors=bias.tolist(),
                         nominal_m=offset.tolist(), double_m=(2*offset).tolist()))
    if len({r['job']['sku'] for r in rows})!=36 or sum(r['job']['training_sku'] for r in rows)!=40:
        raise ValueError('wrong product coverage')
    for j in range(36):
        block=rows[j::36]
        if len({(r['job']['actor'],r['trace']) for r in block})!=1:
            raise ValueError('inconsistent actor or station across seeds')
    if len({tuple(r[k]) for r in rows for k in ('nominal_m','double_m')})!=360:
        raise ValueError('duplicate perturbation')
    return dict(reference=digest, rows=rows, lift_reference='new_nominal_before_policy',
                scales=[1,2], development_only=False)
