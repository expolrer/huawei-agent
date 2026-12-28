"""Replay original jaw screens and compare against fixed 10 um samples, offline only."""
from pathlib import Path
import json
import sys

here=Path(__file__).resolve().parent
prev=here.parent/'longTilt29.bbcyjazJ'
sys.path.insert(1,str(prev))
from audit_multi_pose import checked,sources
from long_tilt_screen import inputs,schedule
from long_visual_probe import screen_visual


def main():
    sources(prev,'9f2946c3dad71c8eb2f17af98278b7a6eedc6533054442e3c64eaf9622d3fd04')
    raw=checked(here.parent/'longOpen29.2CntOoQU/entry.jsonl',
        '728ecd11ed744f14cdad9d4cb1f5497ab0bf70f5a661b9939ae22aa7efc6b495')
    plan,*rows=map(json.loads,raw.splitlines())
    ref=schedule(here.parent)[0]
    assert ref['case']==plan['case'] and ref['index']==plan['index'] and ref['eligible']
    folder,_,t,obs=inputs(here.parent,ref)
    for m,r in zip(plan['margins'],rows,strict=True):
        args=folder,t,*obs,.065,56,.025
        prior=screen_visual(*args,margin=m)
        assert m==r['margin'] and json.loads(json.dumps(prior))==r['pads']
        dense=screen_visual(*args,margin=m,dense=True)
        assert all(a[:3]==b[:3] for a,b in zip(prior,dense,strict=True))
        print(json.dumps(dict(margin=m,motion_authorized=False,dense=dense),allow_nan=False),flush=True)
    print('complete')


if __name__=='__main__' and __debug__:
    main()
