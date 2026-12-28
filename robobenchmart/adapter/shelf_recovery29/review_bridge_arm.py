"""Compare matched, offline arm screens. No dynamic acceptance."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from review_can_transfer import sides


def load(path, expected):
    data=path.read_bytes()
    rows={}
    for line in data.splitlines(keepends=True):
        if not line.endswith(b'\n'):
            break
        r=json.loads(line)
        c=r['candidate']
        key=c['case'],c['index']
        if (key in rows or r['motion_authorized'] is not False or c!=expected[key]
                or (c['screen'] and r['entry'][:3]!=r['exit'][:3])):
            raise ValueError(key)
        rows[key]=r
    return rows


def score(r):
    candidate=r['candidate']
    if (not candidate['screen'] or candidate['gap'][1]<=0 or
            sorted(p['offset_mm'] for p in candidate['pads'])!=[-1,0,1] or
            not all(p['status']=='bilateral' and 0<=p['peak_mm']<=3 for p in candidate['pads'])):
        return {}
    ins=sides(r['entry'][3])
    exits=sides(r['exit'][3])
    summary={}
    for side,a in ins.items():
        b=exits[side]
        if any(len(s)!=4 or s[1:3]!=[24,0] for s in (a,b)):
            summary[side]=('IK',None)
            continue
        m=b[3]
        checks=dict(entry=len(a[3])==2 and all(g[0]>0 and not hits for g,hits in a[3]),
                    arm=m['arm'][0][0]>0 and not m['arm'][1],
                    payload=m['payload_start'][1]=='shelf' and m['payload_min_after_1mm'][0]>0
                            and m['withdraw_min'][0]>0 and m['exit_mm']>=2,
                    lane=m['lane'][0]=='shelf_arm_frames_passed' and m['lane'][1]>0,
                    exit=m['arm_exit'][0] is True and m['arm_exit'][2]>=2)
        summary[side]=(','.join(k for k,v in checks.items() if not v) or 'geometry_only',m['arm'][0][0])
    return summary


def review(root):
    data=(root/'bridgeAngles29.muSEZ3X0/run.log').read_bytes()
    if hashlib.sha256(data).hexdigest()!='7a154c3623ad68c6948327044639b6d3e3a2818c0cc7e5d168fd3351a76045e9':
        raise ValueError('changed candidate grid')
    expected={}
    for line in data.splitlines():
        if line.startswith(b'{'):
            c=json.loads(line)
            if (c['angle'],c['mm'],c['sign'],c['tilt'])==(65,22,1,-8):
                expected[c['case'],c['index']]=c
    if len(expected)!=22:
        raise ValueError('missing candidate')
    old=load(root/'bridgeArm29.EKewAtHW/arm.jsonl',expected)
    new=load(root/'bridgeOut29.Y8ZPOypQ/arm.jsonl',expected)
    counts=Counter()
    for key in sorted(old.keys() & new.keys()):
        a,b=old[key],new[key]
        trial=root/f'canCouple29.V4nIPzT1/fixture_{key[1]}/vision/full_shelf_visual_readback.json'
        if not (a['source']==b['source']==hashlib.sha256(trial.read_bytes()).hexdigest()
                and a.get('entry')==b.get('entry') and 'path' not in a
                and (not a['candidate']['screen'] or b['path']=='outward_exit')):
            raise ValueError(('unmatched',key))
        pair=score(a),score(b)
        counts[tuple(any(v[0]=='geometry_only' for v in p.values()) for p in pair)]+=1
        print(*key,*pair)
    print('baseline, outward, paired',len(old),len(new),counts)


if __name__=='__main__':
    review(Path.cwd())
