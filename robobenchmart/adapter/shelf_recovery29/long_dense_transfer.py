"""Offline 31-point versus 10 um closure diagnostics on the same visual poses."""
from pathlib import Path
import sys
import json
import hashlib

here=Path(__file__).resolve().parent
parent=here.parent
step=parent/'longStep29.LT8gysfb'
tilt=parent/'longTilt29.bbcyjazJ'
sys.path[1:1]=[str(step),str(tilt)]
from audit_multi_pose import sources,checked
from long_tilt_screen import inputs,schedule,bilateral
from long_visual_probe import screen_visual


def run(check,angle):
    sources(tilt,'9f2946c3dad71c8eb2f17af98278b7a6eedc6533054442e3c64eaf9622d3fd04')
    manifest=checked(step/'source.sha256','192a904baf805317b7cc48506e8bcf93db2084461d85c7fc2ea920c9500f35e4')
    for line in manifest.decode().splitlines():
        sha,name=line.split()
        checked(step/name,sha)
    raw=checked(tilt/'visual.jsonl','39104714830bf2cb8d26fef846130c1ccd19c5103bea68422a3365738de57d55')
    jobs=[]
    for row,r in zip(schedule(parent),map(json.loads,raw.splitlines()),strict=True):
        assert (row['case'],row['index'])==(r['case'],r['index']) and r['motion_authorized'] is False
        if not row['eligible']:
            assert not r['candidates']
            continue
        c,=[x for x in r['candidates'] if (x['height'],x['angle'],x['tilt'],x['setback'])==(.06,angle,-6,.025)]
        jobs.append((row,c))
    rejected={56:'SakeBottle',56.5:'PearCiderBottle'}[angle]
    assert len(jobs)==8 and [(r['case'],r['index']) for r,c in jobs if not c['both']]==[(rejected,1)]
    if angle==56.5:
        prior=checked(parent/'longDense29.18zE2OQ9/screen.log',
                      '839c1ea79728152d47c1315739e3863306139153090f04beed4b9d35b64be9e4')
        for old,(row,_) in zip(map(json.loads,prior.splitlines()[1:-1]),jobs,strict=True):
            assert old['case']==row['case'] and old['index']==row['index'] and not old['motion_authorized']
    for row,c in jobs:
        if check and c['both']:
            continue
        folder,_,trial,obs=inputs(parent,row)
        args=folder,trial,*obs,.060,angle,.025
        coarse=screen_visual(*args,tilt=-6)
        assert json.loads(json.dumps(coarse))==c['paths'] and bilateral(coarse)==c['both']
        if check:
            print('reference reproduced',row['case'],row['index'])
            continue
        dense=screen_visual(*args,tilt=-6,dense=True)
        assert all(a[:3]==b[:3] for a,b in zip(coarse,dense,strict=True))
        print(json.dumps(dict(case=row['case'],index=row['index'],angle=angle,coarse=c['both'],
                              dense=bilateral(dense),paths=dense,motion_authorized=False,
                              visual_sha=hashlib.sha256(raw).hexdigest()),allow_nan=False),flush=True)
    print('complete',flush=True)


if __name__=='__main__':
    if not __debug__ or Path.cwd()!=here or sys.argv[1:2] not in (['--check'],['--offline']) or sys.argv[2:] not in ([],['--half']):
        raise RuntimeError('invalid diagnostic invocation')
    run(sys.argv[1]=='--check',56.5 if sys.argv[2:] else 56)
