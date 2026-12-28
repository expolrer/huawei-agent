"""Archived geometry only. Check the one missing route without authorizing motion."""
from pathlib import Path
import sys
import json

here=Path(__file__).resolve().parent
parent=here.parent
tilt=parent/'longTilt29.bbcyjazJ'
sys.path.insert(1,str(tilt))
from audit_multi_pose import sources,checked
from long_tilt_screen import inputs,schedule,bilateral
from audit_can_arm import evaluate_arm
from audit_long_bands import sides
from audit_fine_scores import stages
from recovery import Rejected


def main():
    sources(tilt,'9f2946c3dad71c8eb2f17af98278b7a6eedc6533054442e3c64eaf9622d3fd04')
    digest='8418d7305cca28057b33223ac7a7c7aacee0105fec975cad5645ff19ee2d82e5'
    raw=checked(parent/'denseHalf29.FcHPqUXb/screen.log',digest)
    rows=[r for r in schedule(parent) if r['eligible']]
    assert len(rows)==8 and raw.splitlines()[-1]==b'complete'
    for trial,r in zip(rows,map(json.loads,raw.splitlines()[1:-1]),strict=True):
        assert (trial['case'],trial['index'])==(r['case'],r['index'])
        assert r['angle']==56.5 and not r['motion_authorized'] and bilateral(r['paths'])
        assert r['coarse']==((r['case'],r['index'])!=('PearCiderBottle',1))
    row,=[x for x in rows if x['case']=='PearCiderBottle' and x['index']==1]
    if sys.argv[1]=='--check':
        return
    folder,assets,t,obs=inputs(parent,row)
    result=dict(case=row['case'],index=1,motion_authorized=False,dense_sha=digest,
                height=.060,angle=56.5,tilt=-6,setback=.025)
    try:
        for key,lift in [('entry',False),('exit','outward_exit')]:
            result[key]=evaluate_arm(folder,assets,t,*obs,fine=True,transfer=True,
                long_neck='entry56.5',setback=.025,lift=lift,band_height=.060,neck_tilt=-6)
    except Rejected as exc:
        result['rejection']=str(exc)
    result=json.loads(json.dumps(result,allow_nan=False))
    result['sides']=sides(result)
    result['failures']=stages(json.loads(json.dumps(result)))
    print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':
    if not __debug__ or Path.cwd()!=here or sys.argv[1:] not in (['--check'],['--offline']):
        raise RuntimeError('invalid invocation')
    main()
