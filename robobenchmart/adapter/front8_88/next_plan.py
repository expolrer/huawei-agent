"""Matched development blocks and reserved evaluation IDs for full shelves."""
import csv
import json
from paired_holdout import repair_plan


def paired_rows(dataset):
    base=repair_plan(dataset)
    rows=[dict(row,seed=2026150000+row['id']) for row in base]
    reserved=[2026160000+i for i in range(180)]
    used={int(row['seed']) for row in csv.DictReader((dataset/'planned.csv').open())}
    controls=dataset/'dev_controls'
    paired={'matched_base01','matched_base02','matched_base03','matched_route01',
            'prep024_repeat','prep024_repeat02','prep024_fixed02','fixed_base01','fixed_route01','duff_origin02'}
    for path in dataset.rglob('protocol.json'):
        protocol=json.loads(path.read_bytes())
        entries=protocol.get('rows',[])
        if path.parent.parent==controls and path.parent.name in paired:
            assert entries==rows
            assert protocol['development_only'] is True and protocol['reserved_seeds']==reserved
            if path.parent.name.startswith('prep024'):
                assert protocol['diagnostic_only'] is True
            continue
        used.update(int(row['seed']) for row in entries if isinstance(row,dict) and 'seed' in row)
    ids={row['seed'] for row in rows}.union(reserved)
    assert len(ids)==360 and not ids.intersection(used)
    assert len({row['sku'] for row in rows})==36
    for i in range(36):
        assert len(rows[i::36])==5 and len({row['actor'] for row in rows[i::36]})==1
    return rows
