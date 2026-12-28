"""Join passive fall, same-side approach and withdrawal audits. No motion."""
from collections import Counter
import hashlib
import math
from pathlib import Path

from audit_multi_pose import audit
from review_can_transfer import read, sides


def classify(row):
    if row['disturbance']!='clear':
        return [row['disturbance']]
    if 'error' in row:
        return [row['error'].strip().splitlines()[-1]]
    if not row['eligible']:
        return ['pads']
    entry,withdraw=sides(row['entry']),sides(row['geometry'])
    if len(row['audit_error_mm_deg'])!=2 or not all(math.isfinite(x) and x>=0 for x in row['audit_error_mm_deg']):
        raise ValueError('invalid diagnostic error')
    reasons=set()
    for side,p in sides(row['pads']).items():
        if side not in row['eligible']:
            continue
        a,b=entry[side],withdraw[side]
        if any(len(x)!=4 or x[1:3]!=[24,0] for x in (p,a,b)):
            reasons.add('IK')
            continue
        if sorted(d['offset_mm'] for d in p[3])!=[-1,0,1] or not all(
                d['status']=='bilateral' and 0<=d['peak_mm']<=3 for d in p[3]):
            reasons.add('pads')
            continue
        m=b[3]
        bad=set()
        if len(a[3])!=2:
            raise ValueError('incomplete entry')
        for name,(d,hits) in zip(('approach','insert'),a[3]):
            if hits or not d[0]>0:
                bad.add(name+':'+d[-1].split('.')[-1].split(':')[0])
        if m['arm'][1] or not m['arm'][0][0]>0:
            bad.add('lift:'+m['arm'][0][-1].split('.')[-1].split(':')[0])
        if not (m['payload_start'][1]=='shelf' and m['payload_min_after_1mm'][0]>0
                and m['withdraw_min'][0]>0 and m['exit_mm']>=2):
            bad.add('payload')
        if not (m['lane'][0]=='shelf_arm_frames_passed' and m['lane'][1]>0
                and m['arm_exit'][0] is True and m['arm_exit'][2]>=2):
            bad.add('lane/exit')
        if not bad:
            return ['geometry_only']
        reasons.update(bad)
    return sorted(reasons)


def review(root):
    job=root/'canCouple29.V4nIPzT1'
    expected={(group['case'],t['index']):t['contact'] for group in audit(job) for t in group['trials']}
    sha={i:hashlib.sha256((job/f'fixture_{i}/vision/full_shelf_visual_readback.json').read_bytes()).hexdigest()
         for i in range(5)}
    rows=read(root/'canBridge29.D6jmC0VN/screen.jsonl')
    counts=Counter()
    for key,row in sorted(rows.items()):
        if row['motion_authorized'] is not False or row['source']!=sha[key[1]] or row['disturbance']!=expected[key]:
            raise ValueError(key)
        label=','.join(classify(row))
        counts[label]+=1
        if label=='geometry_only':
            print(*key,label,row['audit_error_mm_deg'])
    print('reviewed',len(rows),'pending',len(expected)-len(rows),counts)


if __name__=='__main__':
    review(Path.cwd())
