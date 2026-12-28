"""Fixed-parameter transfer to the other seven archived long-neck fixtures."""
import hashlib
import json
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
parent=here.parent
source=parent/'longInset29.N7kWLJhA'
sys.path.insert(1,str(source))
sys.path[2:2]=[str(parent/'longStep29.LT8gysfb'),str(parent/'longTilt29.bbcyjazJ')]
import audit_can_arm
import long_edge_probe as probe


def main():
    raw=probe.checked(source/'source.sha256','a231a912484dbd86041597c955a44594e54d4764d64695ab82d4dc2e5c3abec8')
    for line in raw.decode().splitlines():
        digest,name=line.split()
        probe.checked(source/name,digest)
    probe.main()
    assert Path(audit_can_arm.__file__).resolve()==source/'audit_can_arm.py'
    assert probe.evaluate_arm is audit_can_arm.evaluate_arm
    with (source/'screen.log').open('rb') as f:
        for _ in range(3):
            line=f.readline()
    assert hashlib.sha256(line).hexdigest()=='ca4b49ea6752b9d8583ad112399f868320515a935528872b5b547714c49e5761'
    origin=json.loads(line)
    keys=('height','angle','tilt','setback')
    h,a,k,s=(origin[x] for x in keys)
    assert (h,a,k,s)==(.060,56.5,-6,.02525) and probe.bilateral(origin['paths'])
    assert all(x['clear'] for x in probe.sides(origin).values())
    rows=[r for r in probe.schedule(parent) if r['eligible'] and
          (r['case'],r['index'])!=('SakeBottle',1)]
    assert len({(r['case'],r['index']) for r in rows})==len(rows)==7
    old=parent/'longCrossInset29.iL742jIO'
    probe.checked(old/'source.sha256','55d4cd18edb96f388f84826d969383251613615708959f0bd3f453c822c4b231')
    log=probe.checked(old/'screen.log','a01a25b713ebe106c3fb5d8c698d03a97367317e10ab02d5950031393e662b09')
    completed=list(map(json.loads,log.splitlines()[3:8]))
    assert log.endswith(b'ValueError: outside wrist tilt diagnostic\n')
    for r,expected in zip(completed,rows[:5],strict=True):
        assert all(r[key]==expected[key] for key in ('case','index'))
        assert all(r[key]==origin[key] for key in keys) and not probe.bilateral(r['paths'])
    rows=rows[5:]
    if len(sys.argv)==2:
        return
    print(json.dumps([(r['case'],r['index']) for r in rows]),flush=True)
    for row in rows:
        folder,assets,t,obs=probe.inputs(parent,row)
        r=dict(case=row['case'],index=row['index'],motion_authorized=False,
               height=h,angle=a,tilt=k,setback=s)
        try:
            r['paths']=probe.screen_visual(folder,t,*obs,h,a,s,tilt=k,dense=True)
            if probe.bilateral(r['paths']):
                for key,lift in [('entry',False),('exit','outward_exit')]:
                    r[key]=probe.evaluate_arm(folder,assets,t,*obs,fine=True,transfer=True,
                        long_neck=f'entry{a}',setback=s,lift=lift,band_height=h,neck_tilt=k)
                r=json.loads(json.dumps(r,allow_nan=False))
                r['sides']=probe.sides(r)
        except probe.Rejected as exc:
            r['rejection']=str(exc)
        print(json.dumps(r,allow_nan=False),flush=True)
    print('complete',flush=True)


if __name__=='__main__':
    if not __debug__ or Path.cwd()!=here or sys.argv[1:] not in (['--check'],['--check','--offline']):
        raise RuntimeError('invalid invocation')
    main()
