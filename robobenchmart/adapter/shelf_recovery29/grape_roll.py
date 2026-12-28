"""Offline only: rotate jaw axis about insertion without moving the vision target."""
import hashlib
import json
import sys
from pathlib import Path
from bridge_residual import observation, archived_scene, compare_pads, evaluate_arm, run


def main(root, check):
    run(root,True)
    raw=(root/'grapeTilt29.8jQMyKml/run.log').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='dcfbc7befeade1f7acb08e8579dae965c3d0c11e86d5146c4daa601f3b60512b'
    rows=[json.loads(s) for s in raw.splitlines() if s.startswith(b'{')]
    args=observation(root,'GrapeSodaCan',0)
    folder,assets,t,fit,x,model=args
    _,scene=archived_scene(folder,assets,t['neighbor_audit']['target'])
    source=hashlib.sha256((folder.parent/'full_shelf_visual_readback.json').read_bytes()).hexdigest()
    assert len(rows)==512 and all(r['source']==source and r['motion_authorized'] is False for r in rows)
    bases=[r['candidate'] for r in rows if r['candidate']['gap'][1]>0]
    assert len(bases)==38 and not any(c['screen'] for c in bases)
    best=None
    for c in bases[:1] if check else bases:
        params=dict(angle=c['angle'],tilt=c['tilt'],offset=c['offset'])
        def probe(mm,roll,**kw):
            return compare_pads(folder,fit,x,model,**params,setback=mm*.001,roll=roll,**kw)
        assert list(probe(c['mm'],0,obstacles=scene)[-1])==c['gap']
        for roll in (-6,-4,-2,-1,1,2,4,6):
            gap=probe(c['mm'],roll,obstacles=scene)[-1]
            pads=probe(c['mm'],roll,closure=True) if gap[1]>0 else []
            ok=sorted(p['offset_mm'] for p in pads)==[-1,0,1] and all(
                p['status']=='bilateral' and p['step']>0 and 0<=p['peak_mm']<=3 for p in pads)
            record=dict(candidate=dict(c,roll=roll,gap=gap,pads=pads,screen=ok),
                        motion_authorized=False,source=source)
            print(json.dumps(record,allow_nan=False),flush=True)
            if ok and (best is None or gap[1]>best['candidate']['gap'][1]):
                best=record
    if best and not check:
        c=best['candidate']
        for key,mode in [('entry',False),('exit','outward_exit')]:
            best[key]=evaluate_arm(*args,fine=True,transfer=True,setback=.001*c['mm'],
                diagnostic_band=(c['angle'],c['offset'],c['tilt']),lift=mode,roll=c['roll'])
        with Path(__file__).with_name('grape.json').open('x') as stream:
            json.dump(best,stream,allow_nan=False)


if __name__=='__main__':
    assert sys.argv[1:] in (['--check'],['--run'])
    main(Path.cwd(),sys.argv[1]=='--check')
