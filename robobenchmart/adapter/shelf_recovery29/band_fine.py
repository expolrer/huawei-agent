"""Archived short-can geometry. Fixed axial band follows the measured axis direction."""
from bridge_residual import observation, archived_scene, screen, evaluate_arm, run
from pathlib import Path
from itertools import product
import hashlib
import json
import sys


def main(root):
    run(root, True)
    raw=(root/'bridgeResidual29.HwD4aH0V/run.log').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='574abe04a9a2087c1d165f3e97667a898f181c9ea05458f347a27a3226fc59b9'
    rows=[json.loads(line) for line in raw.splitlines() if line.startswith(b'{')]
    keys={(r['candidate']['case'], r['candidate']['index']) for r in rows}
    assert len(keys)==4 and len(rows)==760
    for sku,i in sorted(keys):
        prior=[r for r in rows if (r['candidate']['case'],r['candidate']['index'])==(sku,i)]
        if any(r['candidate']['screen'] for r in prior):
            continue
        path=root/f'canCouple29.V4nIPzT1/fixture_{i}/vision/full_shelf_visual_readback.json'
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert len(prior)==190 and all(r['source']==digest for r in prior)
        print(sku,i,flush=True)
        if sys.argv[1]=='--check':
            continue
        args=observation(root,sku,i)
        _,scene=archived_scene(args[0],args[1],args[2]['neighbor_audit']['target'])
        extent=min(.026,max(0.,float(args[-1].z[-1])/2-.038))
        sign=-1 if args[3]['upright'][0]>0 else 1
        assert extent>0
        with (Path(__file__).parent/f'{sku}_{i}.jsonl').open('x') as f:
            for angle,tilt,ratio,mm in product(range(54,71,2),(-16,-12,-8,-4,0),(.25,.5,.75,1),(23,25,26)):
                item=screen(args,angle,sign*ratio*extent,tilt,mm,scene)
                item.update(case=sku,index=i,ratio=sign*ratio)
                print(json.dumps(dict(candidate=item,source=digest,motion_authorized=False),allow_nan=False),
                      file=f,flush=True)
        records=list(map(json.loads,(Path(__file__).parent/f'{sku}_{i}.jsonl').read_bytes().splitlines()))
        viable=[r for r in records if r['candidate']['screen']]
        print(sku,len(viable),flush=True)
        if not viable:
            continue
        # Best clearance is a post-hoc diagnostic, never a live command.
        record=max(viable,key=lambda r:r['candidate']['gap'][1])
        c=record['candidate']
        for label,mode in [('entry',False),('exit','outward_exit')]:
            record[label]=evaluate_arm(*args,fine=True,transfer=True,setback=c['mm']*.001,
                lift=mode,diagnostic_band=(c['angle'],c['offset'],c['tilt']))
        with (Path(__file__).parent/f'{sku}_{i}.json').open('x') as f:
            json.dump(record,f,allow_nan=False)


if __name__=='__main__':
    assert sys.argv[1:] in (['--check'],['--run'])
    main(Path.cwd())
