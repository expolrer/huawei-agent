"""Recheck the same 55-degree, high-clearance alternative across all four fixtures."""
from bridge_residual import observation, archived_scene, screen, evaluate_arm, run
from pathlib import Path
import json
import hashlib
import sys


def main(root):
    run(root,True)
    source=root/'bridgeResidual29.HwD4aH0V/run.log'
    rows=[json.loads(line) for line in source.read_bytes().splitlines() if line.startswith(b'{')]
    assert len(rows)==760
    candidates=[r for r in rows if tuple(r['candidate'][k] for k in ('angle','ratio','tilt','mm'))==(55,-1,-16,25)]
    assert len(candidates)==len({r['candidate']['case'] for r in candidates})==4
    for r in candidates:
        c=r['candidate']
        sku,i=c['case'],c['index']
        folder=root/f'canCouple29.V4nIPzT1/fixture_{i}/vision'
        assert hashlib.sha256((folder/'full_shelf_visual_readback.json').read_bytes()).hexdigest()==r['source']
        assert r['motion_authorized'] is False
        print(sku,i,c['screen'],flush=True)
        if not c['screen'] or sys.argv[1]=='--check':
            continue
        args=observation(root,sku,i)
        _,scene=archived_scene(args[0],args[1],args[2]['neighbor_audit']['target'])
        off=-min(.026,max(0.,float(args[-1].z[-1])/2-.038))
        check=screen(args,55,off,-16,25,scene)
        assert dict(json.loads(json.dumps(check)),case=sku,index=i,ratio=-1)==c
        for label,mode in [('entry',False),('exit','outward_exit')]:
            r[label]=evaluate_arm(*args,fine=True,transfer=True,setback=.025,
                lift=mode,diagnostic_band=(55,off,-16))
        with (Path(__file__).parent/f'{sku}_{i}.json').open('x') as f:
            json.dump(r,f,allow_nan=False)


if __name__=='__main__':
    assert sys.argv[1:] in (['--check'],['--run'])
    main(Path.cwd())
