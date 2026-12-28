"""Screen completed passive can groups; no simulator or control commands."""
import ast
import contextlib
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback

from audit_multi_pose import audit, finished_groups
from audit_can_pixels import run
from can_visual_closure import predict


def eligible(rows):
    if sorted(r[0] for r in rows) != [-1, 1]:
        raise ValueError("expected two grasp sides")
    return [s for s,*rest in rows if len(rest)==3 and rest[:2]==[24,0]
            and isinstance(rest[2],list)
            and sorted(p['offset_mm'] for p in rest[2])==[-1,0,1]
            and all(p['status']=='bilateral' for p in rest[2])]


def screen(job,i,rows,bridge=False):
    trial=job/f'fixture_{i}'
    vision=trial/'vision'
    raw=(vision/'full_shelf_visual_readback.json').read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    trials=json.loads(raw)['trials']
    for group in rows:
        sku=group['case']
        record,=[r for r in group['trials'] if r['index']==i]
        entry=dict(index=i,case=sku,disturbance=record['contact'],source=digest,
                   eligible=[],motion_authorized=False)
        if record['contact']=='clear':
            try:
                t,=[r for r in trials if r['case']==sku]
                pads=predict(vision/(sku+'_tip'),job.parents[2]/'shelf_recovery_assets_v01',
                             sku,t['station'],t['shelf_from_world'],t['nominal_box_shelf_m'],
                             t['search_box_shelf_m'],bridge=bridge)
                entry['pads']=pads
                entry['eligible']=eligible(pads)
                if entry['eligible']:
                    buf=io.StringIO()
                    for lift in ([False,'exit'] if bridge else ['exit']):
                        buf=io.StringIO()
                        with contextlib.redirect_stdout(buf):
                            run(trial,filter_shelf=True,transfer=True,shape_tilt=True,
                                lift=lift,only=sku,rise_mm=30,bridge=bridge)
                        name,case,mm,angle,body=buf.getvalue().strip().split(' ',4)
                        if (name,case)!=(trial.name,sku):
                            raise ValueError('withdrawal identity')
                        result=ast.literal_eval(body)
                        if not isinstance(result,tuple) or len(result)!=4:
                            raise ValueError('withdrawal rejected: '+body)
                        entry['geometry' if lift else 'entry']=result[3]
                        entry['audit_error_mm_deg']=[float(mm),float(angle)]
                json.dumps(entry,allow_nan=False)
            except Exception:
                entry.pop('geometry',None)
                entry['error']=traceback.format_exc()
        yield entry


def main():
    here=Path(__file__).resolve().parent
    job=here.parent/'canCouple29.V4nIPzT1'
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    bridge=sys.argv[2:]==['--bridge']
    assert bridge or not sys.argv[2:]
    with (job.parent/(job.name+('.bridge.lock' if bridge else '.closure.lock'))).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        group=list(audit(job,completed_only=True))
        assert len(group)==11
        if sys.argv[1]=='--check':
            print('checked',len(group),len(group[0]['trials']))
            return
        assert sys.argv[1]=='--run'
        deadline=time.monotonic()+7200
        with (here/'screen.jsonl').open('x') as stream:
            for i in range(5):
                while finished_groups((job/'batch.log').read_text())<=i:
                    if time.monotonic()>deadline or not Path('/proc/603810').exists():
                        raise RuntimeError('missing completed group')
                    time.sleep(10)
                group=list(audit(job,completed_only=True))
                for entry in screen(job,i,group,bridge):
                    print(json.dumps(entry,allow_nan=False),file=stream,flush=True)
                    print(i,entry['case'],entry['disturbance'],entry['eligible'],
                          entry.get('error','').strip().splitlines()[-1:],flush=True)


if __name__=='__main__':
    main()
