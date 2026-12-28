"""Same candidate on every bridge case. Archived geometry only scores paths."""
import json
import hashlib
from pathlib import Path
import sys
from audit_can_arm import evaluate_arm
from bridge_angles import observation
from review_bridge import read,review,classify


def main(root):
    review(root)
    rows=read(root/'canBridge29.D6jmC0VN/screen.jsonl',
              '7c688146a543d6520f89db60d922ff24b7cebdaf21efdf022da7468f720c94e3')
    keys={k for k,r in rows.items() if any(s.startswith('insert:') for s in classify(r))}
    if len(keys)!=22 or sys.argv[1:] not in (['--check'],['--run'],['--outward']):
        raise ValueError('unexpected screen')
    raw=(root/'bridgeAngles29.muSEZ3X0/run.log').read_bytes()
    if hashlib.sha256(raw).hexdigest()!='7a154c3623ad68c6948327044639b6d3e3a2818c0cc7e5d168fd3351a76045e9':
        raise ValueError('changed hand diagnostic')
    records=[json.loads(line) for line in raw.splitlines() if line.startswith(b'{')]
    if sys.argv[1]=='--check':
        print('checked',len(keys))
        return
    with (Path(__file__).parent/'arm.jsonl').open('x') as stream:
        for key in sorted(keys):
            sku,i=key
            r,=[r for r in records if (r['case'],r['index'])==key and
                (r['angle'],r['mm'],r['sign'],r['tilt'])==(65,22,1,-8)]
            entry=dict(candidate=r,source=rows[key]['source'],motion_authorized=False)
            if r['screen']:
                args=observation(root,sku,i)
                mode_exit='outward_exit' if sys.argv[1]=='--outward' else 'exit'
                entry['path']=mode_exit
                for label,mode in [('entry',False),('exit',mode_exit)]:
                    entry[label]=evaluate_arm(*args,fine=True,transfer=True,setback=.022,
                                              shape_tilt=True,lift=mode,opposite_band=True)
            print(json.dumps(entry,allow_nan=False),file=stream,flush=True)
            print(sku,i,r['screen'],flush=True)


if __name__=='__main__':
    main(Path.cwd())
