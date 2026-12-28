"""Paired height ablation on the archived 202614 development cohort."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from audit_common_prefix import compare
from audit_carry_pose import audit

DIGESTS={
    'carry_wide11':'3b048e074bb9e045c2a2acc03c9f032da9cb25cde89b22e6744fc22dc3c7d906',
    'carry_lower01':'8301c31b595dd9d46a6c703dd4c747a335d7d650008921df4fc638bf94dc5ad0',
    'carry_coverage01':'d06087110d000b83747f32e307158859f1e5be71a308772ee781b8e4af1c3f7e',
    'carry_lowcoverage01':'1561f9132d4c0e49338bf50760b96f92532f11dff5506008ee198ef8afcb556c',
}


def checked(path,key):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=key:
        raise ValueError(path)
    return raw


def measures(d,rec):
    for name,digest in rec['hashes'].items():
        checked(d/name,digest)
    assert {'poses.npy','geometry.npz','movie.npz','post_step.npz','result.json','trace.jsonl'}<=rec['hashes'].keys()
    result=json.loads((d/'result.json').read_bytes())
    assert rec['handoff']==result['passed']
    reason=result.get('reason') or ''
    stage='handoff' if rec['handoff'] else 'physical' if 'unexpected physical contact' in reason else 'planner' if reason.startswith('New/recurrent') else 'other'
    trace=[json.loads(s) for s in (d/'trace.jsonl').read_text().splitlines()]
    data=dict(stage=stage,held6=rec['held6'],exit6=rec['clear17mm6'])
    if any(t['attached'] for t in trace):
        rows=audit(d)
        worst=min(rows,key=lambda r:r['projected_gap_mm'])
        data.update(intervals=len(rows)-1,min_gap_mm=worst['projected_gap_mm'],
                    min_at=rows.index(worst),max_inward_mm=-min(r['relative_translation_mm'] for r in rows),
                    gap_change_mm=worst['gap_change_mm'])
    return data


def paired(root):
    if not __debug__:
        raise ValueError('requires assertions')
    for old,new in [('carry_wide11','carry_lower01'),('carry_coverage01','carry_lowcoverage01')]:
        a,b=[root/x for x in (old,new)]
        plans=[json.loads((d/'protocol.json').read_bytes()) for d in (a,b)]
        for key in ('rows','run_ids','wide','diagonal','measured','conditions'):
            assert plans[0][key]==plans[1][key]
        assert plans[0]['wide']==11 and plans[0].get('lower_m',0)==0 and plans[1]['lower_m']==.008
        results=[json.loads(checked(d/'results.json',DIGESTS[d.name])) for d in (a,b)]
        for c in ('transfer_nominal','transfer_double'):
            for i,left,right in zip(plans[0]['run_ids'],results[0][c],results[1][c],strict=True):
                path=Path(c)/'lift8'/f'{i:03}'
                job=plans[0]['rows'][i]
                assert job['seed']==2026140000+i and job['id']==i
                row=dict(seed=job['seed'],sku=job['sku'],scale=c)
                for label,d,rec in [('base',a,left),('low',b,right)]:
                    assert all(rec[k]==job[k] for k in ('id','seed','sku'))
                    assert json.loads((d/path/'station.json').read_bytes())['job']==job
                    row.update({label+'_'+k:v for k,v in measures(d/path,rec).items()})
                diff=compare(a/path,b/path)
                assert diff['common']==182 and diff['diverged']
                assert max(diff[k] for k in ('arm_rad','jaw_mm','base_mm','lift_mm','foot86_mm','rotation_deg'))<1e-10
                yield row


if __name__=='__main__':
    rows=list(paired(Path('front400_v2/dev_controls')))
    assert len(rows)==len({(r['seed'],r['scale']) for r in rows})==30
    writer=csv.DictWriter(sys.stdout,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
