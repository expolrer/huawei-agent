"""Matched development blocks and reserved evaluation IDs for full shelves."""
import csv
import hashlib
from pathlib import Path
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
        if path.parent.parent==controls and path.parent.name in ('cherry_origin01','orange_contact01'):
            start,sku=(8,'CherrySodaCan') if path.parent.name=='cherry_origin01' else (22,'OrangeJuicePET')
            assert entries==rows and protocol['development_only'] is True
            assert protocol['reserved_seeds']==reserved
            assert protocol['run_ids']==[r['id'] for r in rows if r['sku']==sku]==list(range(start,180,36))
            assert protocol['baseline_results']=='0abaff7c0cc5f6bd2fb52a2fde7b82020d00943d2fcdec5a88cfc18fe05df2c4'
            assert protocol['matched_plan']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            continue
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
