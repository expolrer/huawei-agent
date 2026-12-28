"""CPU-only paired aperture test on the frozen failed fixture."""
from pathlib import Path
import hashlib
import json
import sys
from bridge_residual import observation, archived_scene, compare_pads, evaluate_arm, run


def main(root, dest, check, mirror=False, shallow=False, lower=False, positive=False):
    run(root, True)
    raw=(root/'bandFine29.Z06N9U0D/GrapeSodaCan_0.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='1c53a213cf707676923b44b631fa5e3147a6eba6f6cbb9e67d6a90e4173a6c54'
    rows=list(map(json.loads,raw.splitlines()))
    assert len(rows)==540 and not any(r['candidate']['screen'] for r in rows)
    args=observation(root,'GrapeSodaCan',0)
    folder,assets,t,fit,cloud,model=args
    digest=hashlib.sha256((folder.parent/'full_shelf_visual_readback.json').read_bytes()).hexdigest()
    assert all(r['source']==digest and r['motion_authorized'] is False for r in rows)
    _,scene=archived_scene(folder,assets,t['neighbor_audit']['target'])
    for gap in (.0009,.0021):
        try:
            compare_pads(folder,fit,cloud,model,margin=gap)
        except ValueError as e:
            assert str(e)=='unexpected jaw margin'
        else:
            raise AssertionError('jaw bound')
    # Negative mesh distances flag contact but do not reliably rank penetration.
    selected=rows
    if shallow:
        selected=[dict(row,probe_mm=mm,sign=sign) for row in rows
                  if row['candidate']['mm']==25 for mm in (27,28,29,30) for sign in (-1,1)]
    if lower:
        selected=[dict(row,probe_mm=mm,sign=sign,angle=angle) for row in rows
                  if row['candidate']['mm']==25 and row['candidate']['angle']==54
                  and row['candidate']['ratio'] in (-1,-.75)
                  for angle in (45,47,49,51,53) for sign in (-1,1) for mm in (22,23,24,25,26)]
        assert len(selected)==500
    if positive:
        selected=[dict(row,probe_mm=mm,sign=1,angle=angle,tilt=tilt) for row in rows
                  if row['candidate']['mm']==25 and row['candidate']['angle']==54
                  and row['candidate']['ratio'] in (-1,-.75) and row['candidate']['tilt']==0
                  for angle in (51,52,53,54,55,56,57,58) for tilt in (2,4,6,8,10,12,14,16)
                  for mm in (22,23,24,25)]
        assert len(selected)==512
    print('all rejected poses',len(selected),flush=True)
    if check:
        selected=sorted(selected,key=lambda r:r['candidate']['gap'][1],reverse=True)[:2]
    best=None
    for row in selected:
        c=dict(row['candidate'])
        def test(**params):
            return compare_pads(folder,fit,cloud,model,angle=c['angle'],offset=c['offset'],
                                tilt=c['tilt'],setback=.001*c['mm'],**params)
        assert list(test(obstacles=scene)[-1])==c['gap']
        if positive:
            c['tilt']=row['tilt']
        if lower or positive:
            c['angle']=row['angle']
        if shallow or lower or positive:
            c.update(mm=row['probe_mm'],offset=row['sign']*abs(c['offset']),ratio=row['sign']*abs(c['ratio']))
        elif mirror:
            c.update(offset=-c['offset'],ratio=-c['ratio'])
        margins=(.002,) if shallow or lower or positive else ((.002,.00175,.0015,.00125,.001) if mirror else (.00175,.0015,.00125,.001))
        for margin in margins:
            gap=test(obstacles=scene,margin=margin)[-1]
            pads=test(closure=True,margin=margin) if gap[1]>0 else []
            ok=sorted(p['offset_mm'] for p in pads)==[-1,0,1] and all(
                p['status']=='bilateral' and p['step']>0 and 0<=p['peak_mm']<=3 for p in pads)
            candidate=dict(c,margin=margin,gap=gap,pads=pads,screen=ok)
            record=dict(row,candidate=candidate)
            print(json.dumps(record,allow_nan=False),flush=True)
            if ok and (best is None or gap[1]>best['candidate']['gap'][1]):
                best=record
    if not check and best:
        b=best['candidate']
        for key,mode in [('entry',False),('exit','outward_exit')]:
            best[key]=evaluate_arm(*args,fine=True,transfer=True,setback=.001*b['mm'],
                diagnostic_band=(b['angle'],b['offset'],b['tilt']),lift=mode,margin=b['margin'])
        with (dest/'grape.json').open('x') as stream:
            json.dump(best,stream,allow_nan=False)


if __name__=='__main__':
    assert sys.argv[1] in ('--check','--run') and sys.argv[2:] in ([],['--mirror'],['--shallow'],['--lower'],['--positive'])
    main(Path.cwd(),Path(__file__).parent,sys.argv[1]=='--check',**{k[2:]:True for k in sys.argv[2:]})
