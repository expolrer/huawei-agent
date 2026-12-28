"""Offline only: paired inset clearance for the blocked sake fixture."""
from pathlib import Path
import sys
import json

here=Path(__file__).resolve().parent
parent=here.parent
step=parent/'longStep29.LT8gysfb'
tilt=parent/'longTilt29.bbcyjazJ'
sys.path[1:1]=[str(step),str(tilt)]
from audit_multi_pose import sources,checked
from long_tilt_screen import inputs,schedule,bilateral
from long_visual_probe import screen_visual
from audit_can_arm import evaluate_arm
from audit_long_bands import sides
from audit_fine_scores import stages
from recovery import Rejected


def main():
    sources(tilt,'9f2946c3dad71c8eb2f17af98278b7a6eedc6533054442e3c64eaf9622d3fd04')
    manifest=checked(step/'source.sha256','192a904baf805317b7cc48506e8bcf93db2084461d85c7fc2ea920c9500f35e4')
    for line in manifest.decode().splitlines():
        digest,name=line.split()
        checked(step/name,digest)
    raw=checked(tilt/'score.jsonl','738d6af93ad54980ca3b721ffa27b8101d07fc7a57a73b7aa568e646022d1247')
    row,=[r for r in schedule(parent) if r['eligible'] and r['case']=='SakeBottle' and r['index']==1]
    prior,=[r for r in map(json.loads,raw.splitlines()) if r['case']=='SakeBottle' and r['index']==1
            and (r['height'],r['angle'],r['tilt'])==(.060,56.5,-6)]
    assert all('insert' in x for x in stages(prior).values())
    checked(parent/'longEdge29.qPzbpcwi/screen.log','9bb5c832a7279e8b087148954af0eb502d0dad43512154c768966c291017eb77')
    axial=checked(parent/'longAxial29.NoJoVW2e/screen.log','38aba890f5e8244a3a395aa091825c1be6f1995dd1c599eea07040b1f9b5f09e')
    prior_rows=list(map(json.loads,axial.splitlines()[2:-1]))
    assert len(prior_rows)==12 and not any(bilateral(r['paths']) for r in prior_rows)
    if sys.argv[1]=='--check':
        return
    folder,assets,t,obs=inputs(parent,row)
    grid=[(s,a,k) for s in (.02525,.0255,.02575) for a in (56.5,56) for k in (-6,-4)]
    print(json.dumps(grid),flush=True)
    h=.060
    for s,a,k in grid:
        r=dict(case='SakeBottle',index=1,height=h,angle=a,tilt=k,setback=s,motion_authorized=False)
        try:
            r['paths']=screen_visual(folder,t,*obs,h,a,s,tilt=k,dense=True)
            if bilateral(r['paths']):
                for key,lift in [('entry',False),('exit','outward_exit')]:
                    r[key]=evaluate_arm(folder,assets,t,*obs,fine=True,transfer=True,
                        long_neck=f'entry{a}',setback=s,lift=lift,band_height=h,neck_tilt=k)
                r=json.loads(json.dumps(r,allow_nan=False))
                r['sides']=sides(r)
                r['failures']=stages(json.loads(json.dumps(r)))
        except Rejected as exc:
            r['rejection']=str(exc)
        print(json.dumps(r,allow_nan=False),flush=True)
    print('complete',flush=True)


if __name__=='__main__':
    if not __debug__ or Path.cwd()!=here or sys.argv[1:] not in (['--check'],['--offline']):
        raise RuntimeError('invalid invocation')
    main()
