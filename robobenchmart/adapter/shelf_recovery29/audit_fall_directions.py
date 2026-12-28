"""Compare geometric and measured side impacts. No robot commands."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from audit_shape_falls import lateral_geometry,compare_surveys,relation

def observations(root):
    runs=root/'audits/recovery_v02'
    dirs=[runs/name/'vision' for name in ('shapeFallSurvey29.I5ymGFX3','shapeMirror29.PnkxnIbr')]
    runs_by_case=[]
    for folder,digest in zip(dirs,('2e9ce1ffc2ff8deb4eab46e3b9027644c59271586df55b7106ec18b4bad8d8f1',
                                   'be38c693c8912fe0106bc28beebfdfb386153a48afc166b9614212479ca5fac8')):
        raw=(folder/'full_shelf_visual_readback.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        runs_by_case.append({t['case']:t for t in json.loads(raw)['trials']})
    geo={(r['sku'],r['sign']):r for r in lateral_geometry(dirs[0]/'scene',root/'shelf_recovery_assets_v01')}
    assert len(geo)==72
    for case,positive,negative in compare_surveys(*dirs):
        for n,(kind,deck) in enumerate((positive,negative)):
            t=runs_by_case[n][case]
            sku=t['neighbor_audit']['target'].split('.')[-1].split(':')[0]
            sign=1-2*n
            g=geo[sku,sign]
            c=t['active_view'].get('contact_verdict')
            if c:
                events=c['disturbance_collisions']
                steps=c['disturbance_steps']
            else:
                report=json.loads((dirs[n]/(case+'_tip')/'disturbance_contacts.json').read_bytes())
                events=report['hits']
                steps=report['steps']
            assert steps==800 and t['neighbor_audit']['disturbance_substeps']==500 and kind!='incomplete'
            hits=[x for x in events if x['kind']=='target_stock' and relation(x['pair'])=='adjacent']
            first=min((x['first']-300 for x in hits),default=None)
            assert (first is not None)==('adjacent' in kind) and (not hits or first>0)
            frame=t['samples'][0]
            assert frame['tick']==5
            axis=frame.get('catalog_pose',{}).get('upright')
            # Treat the fitted cylinder axis as unoriented. Only a visual diagnostic.
            observed=None if axis is None else (1 if axis[0]>0 else -1 if axis[0]<0 else 0)
            upper=None if axis is None or abs(axis[2])<.1 else observed*(1 if axis[2]>0 else -1)
            yield dict(sku=sku,level=t['slot'][0],column=t['slot'][1],direction=sign,
                       rigid_pivot_deg=g['first_neighbor_deg'],contacts=kind,deck=deck,
                       first_adjacent_substep=first,visual_direction_tick5=observed,
                       upper_axis_tick5=upper,before_adjacent=first is None or first>25)

if __name__=='__main__':
    rows=list(observations(Path(sys.argv[1])))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
