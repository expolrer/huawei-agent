"""CPU-only paired inlet diagnostic. No trajectories exported for execution."""
import hashlib
import json
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
prev=here.parent/'longTilt29.bbcyjazJ'
sys.path.insert(1,str(prev))
from audit_multi_pose import sources
from long_tilt_screen import inputs, bilateral, schedule
from audit_can_arm import evaluate_arm
from long_visual_probe import screen_visual


def run():
    sources(prev,'9f2946c3dad71c8eb2f17af98278b7a6eedc6533054442e3c64eaf9622d3fd04')
    row=schedule(here.parent)[0]
    assert (row['case'],row['index'],row['eligible'])==('AmberLagerBottle',3,True)
    raw=(here.parent/'steepScore29.DJdIS26w/screen.jsonl').read_bytes().splitlines()[1]
    assert hashlib.sha256(raw).hexdigest()=='216773ad15726194892703159ab8ce38eced60e0385b35b1e27fbef5ad74bd27'
    folder,assets,t,obs=inputs(here.parent,row)
    margins=[.002,.0015,.001]
    with (here/'entry.jsonl').open('x') as out:
        print(json.dumps(dict(case=row['case'],index=3,margins=margins,motion_authorized=False)),file=out,flush=True)
        for m in margins:
            pads=screen_visual(folder,t,*obs,.065,56,.025,margin=m)
            entry=evaluate_arm(folder,assets,t,*obs,fine=True,transfer=True,
                long_neck='entry56',band_height=.065,setback=.025,margin=m)
            data=json.dumps(dict(margin=m,bilateral=bilateral(pads),pads=pads,entry=entry),allow_nan=False)
            print(data,file=out,flush=True)
            if m==.002 and json.loads(data)['entry']!=json.loads(raw)['entry']:
                raise ValueError('baseline not reproduced')
    print('finished',hashlib.sha256((here/'entry.jsonl').read_bytes()).hexdigest())


if __name__=='__main__' and __debug__:
    run()
