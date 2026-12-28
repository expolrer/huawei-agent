"""Five fixed external disturbances, full shelf planner checks only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from audit_multi_pose import audit, checked
from multi_pose_survey import COUPLE_CASES, FIXTURES

OPEN76='pearBand76Open'
HOLD76='pearBand76Hold'
LIFT76='pearBand76Lift'
APPROACH76=(OPEN76,HOLD76,LIFT76)
CAL76=('pearBand76Cal','pearBand76Slow','pearBand76Sweep',*APPROACH76)


def band():
    value=os.getenv('SIM_LONG_BAND_MM','65')
    if os.getenv('SIM_LONG_ENTRY')=='pearBand75' and value=='75' and 'SIM_PEAR_APERTURE' not in os.environ:
        return .075
    if (os.getenv('SIM_LONG_ENTRY') in ('pearBand76',*CAL76) and value=='76'
            and not any(k.startswith('SIM_PEAR') or k=='SIM_STATIONARY_SWEEP' for k in os.environ)):
        return .076
    if value not in ('60','65'):
        raise ValueError('unsupported long-neck band')
    return int(value)/1000


def entry_settings(case=None):
    mode=os.getenv('SIM_LONG_ENTRY','standard')
    if mode=='standard':
        return 54,-8.,.024
    if mode=='tilt56' and band()==.060:
        return 56,-6.,.025
    if mode=='dense565' and band()==.060:
        return 56.5,-6.,.025
    if mode=='split565' and band()==.060 and (case is None or case in COUPLE_CASES):
        return 56.5,-6.,.02525 if case=='SakeBottle' else .025
    if mode=='pear2475' and band()==.060 and case=='PearCiderBottle':
        return 56.5,-6.,.02475
    if mode=='pear2300' and band()==.060 and case=='PearCiderBottle':
        return 56.25,-6.,.023
    if mode=='pearBand75' and band()==.075 and case=='PearCiderBottle':
        return 56.25,-6.,.023
    if mode in ('pearBand76',*CAL76) and band()==.076 and case=='PearCiderBottle':
        return 56.25,-6.,.023
    if mode in ('sakeMid','sakeDepth','sakeTransition') and band()==.060 and case=='SakeBottle':
        from sake_plan import GRID,DEPTH_GRID,TRANSITION_GRID
        angle,setback=map(float,os.environ['SIM_SAKE_SELECTED'].split(':'))
        if (angle,setback) in {'sakeMid':GRID,'sakeDepth':DEPTH_GRID,'sakeTransition':TRANSITION_GRID}[mode]:
            return angle,-5.,setback
    raise ValueError('unexpected long entry')


def verify_half(parent):
    from audit_long_tilt import inspect
    from audit_fine_scores import stages
    from long_tilt_screen import bilateral
    folder=parent/'longTilt29.bbcyjazJ'
    views,refs,_=inspect(parent)
    visual='39104714830bf2cb8d26fef846130c1ccd19c5103bea68422a3365738de57d55'
    checked(folder/'visual.jsonl',visual)
    score=(folder/'score.jsonl').read_bytes()
    if (folder/'screen.log').read_text().splitlines()[-1]!='finished '+hashlib.sha256(score).hexdigest():
        raise ValueError('unfinished tilt grid')
    digest='8418d7305cca28057b33223ac7a7c7aacee0105fec975cad5645ff19ee2d82e5'
    dense=checked(parent/'denseHalf29.FcHPqUXb/screen.log',digest).splitlines()
    gap=checked(parent/'halfGap29.6urMf99T/screen.log',
                '619729da5c41110d6feea1e8663711122aedf29686b1c0f962e25c52c0417850')
    extra=json.loads(gap.splitlines()[-1])
    assert extra['dense_sha']==digest and dense[-1]==b'complete'
    expected=[(r['case'],r['index']) for r in refs if r['eligible']]
    assert len(views)==15 and len(expected)==8
    for r,key in zip(map(json.loads,dense[1:-1]),expected,strict=True):
        assert (r['case'],r['index'])==key and r['visual_sha']==visual
        assert not r['motion_authorized'] and r['angle']==56.5 and r['dense'] and bilateral(r['paths'])
    remaining=set(expected)
    candidates=[*map(json.loads,score.splitlines()),extra]
    if os.getenv('SIM_LONG_ENTRY')=='split565':
        from audit_multi_pose import sources
        inset=parent/'longInset29.N7kWLJhA'
        tail=parent/'longInsetTailB29.dwCFr6Di'
        sources(inset,'a231a912484dbd86041597c955a44594e54d4764d64695ab82d4dc2e5c3abec8')
        sources(tail,'86dffaab0b653d7814840a109bcd20e6d115a7d78690fc8501c2f426114a80ac')
        first=checked(inset/'screen.log','5878c46b05f84ad8de1a67dbea88387481053a933f9676a81b234f467726d24d').splitlines()
        rest=checked(tail/'screen.log','d592886702a9d0b69528ea709a44a5ca21ca7163544abd900c58a8efb5398dbd').splitlines()
        assert first[-1]==rest[-1]==b'complete'
        sake=list(map(json.loads,[first[2],*rest[3:-1]]))
        assert [r['index'] for r in sake]==[1,0,3]
        assert all(r['case']=='SakeBottle' and bilateral(r['paths']) for r in sake)
        candidates.extend(sake)
    for r in candidates:
        if (r['angle'],r['tilt'],r['setback'])==entry_settings(r['case']) and r['height']==band():
            remaining.remove((r['case'],r['index']))
            if stages(r)!={1:{},-1:{}}:
                raise ValueError('unverified dense route')
    if remaining:
        raise ValueError('missing dense routes')


def verify_tilt(parent):
    from audit_long_tilt import inspect
    from audit_fine_scores import stages
    job=parent/'longTilt29.bbcyjazJ'
    views,_,_=inspect(parent)
    visual='39104714830bf2cb8d26fef846130c1ccd19c5103bea68422a3365738de57d55'
    checked(job/'visual.jsonl',visual)
    # The CPU scorer continues appending. Pin the two completed paired witnesses.
    with (job/'score.jsonl').open('rb') as stream:
        lines=[stream.readline() for _ in range(19)]
    if len(views)!=15 or hashlib.sha256(b''.join(lines)).hexdigest()!='66b4efa16f53773d45fbaa6d7db9ce5a0863c486f2d7eaaac21bfdc2910a0b64':
        raise ValueError('changed tilt evidence')
    for line,index in [(lines[5],3),(lines[18],1)]:
        r=json.loads(line)
        if (r['case']!='AmberLagerBottle' or r['index']!=index or r['visual_sha']!=visual
                or (r['angle'],r['tilt'],r['setback'])!=entry_settings() or r['height']!=band()
                or stages(r)!={1:{},-1:{}}):
            raise ValueError('invalid tilt witness')


def verify_floor(parent):
    from audit_long_bands import compare
    checked(parent/'longFloor29.lMMbIkWD/screen.jsonl',
            '56b162d02cd9488591b4a324492b1704cca9af30f586d27e4060beb4cdd11e8a')
    rows=list(compare(parent))
    assert len(rows)==15
    assert sum(bool(b) and all(s['clear'] for s in b.values()) for _,_,_,b in rows)==6


def validate(parent):
    run=parent/'trimPulse29.hh5FhcUY'
    records={(g['case'],t['index']):t for g in audit(run) for t in g['trials']}
    raw=checked(parent/'longLow29.HGlELS1z/screen.jsonl',
                '4412d8aac008db9e7b61a17c6ea9925d316b56b297704f4aa347bc2565afd38d')
    rows=list(map(json.loads,raw.splitlines()))
    assert len(records)==len(rows)==15
    for r in rows:
        t=records.pop((r['case'],r['index']))
        assert (r['height_m'],r['angle'],r['setback_m'],r['motion_authorized'])==(.065,54,.024,False)
        if t['contact']=='clear' and not t['root_below_deck']:
            assert len(r['pad_paths'])==2 and all(p[1:3]==[24,0] and len(p[3])==3 and
                all(x['status']=='bilateral' for x in p[3]) for p in r['pad_paths'])
        else:
            assert r['contact']==t['contact'] and r['below']==t['root_below_deck']


def reference(parent,out,i):
    vision=parent/'trimPulse29.hh5FhcUY'/f'fixture_{i}'/'vision'
    trials=json.loads((vision/'full_shelf_visual_readback.json').read_bytes())['trials']
    row,=[t for t in trials if t['case']+'_tip'==out.name]
    files=sorted((vision/out.name).glob('*.npz'))
    if len(files)!=12 or row['case'] not in COUPLE_CASES:
        raise ValueError('incomplete long fixture')
    for path in files:
        checked(out/path.name,hashlib.sha256(path.read_bytes()).hexdigest())
    return {k:row[k] for k in ('case','station','nominal_box_shelf_m','search_box_shelf_m','shelf_from_world')}


def review(parent,vision,i):
    doc=json.loads((vision/'full_shelf_visual_readback.json').read_bytes())
    original=parent/'trimPulse29.hh5FhcUY'/f'fixture_{i}'/'vision/full_shelf_visual_readback.json'
    ref=json.loads(original.read_bytes())
    assert doc['aligned_stations_sha256']==ref['aligned_stations_sha256']
    assert doc['loaded_product_actors']==108 and doc['row_gap3']['counts']==[36]*3
    assert sorted(t['case'] for t in doc['trials'])==sorted(COUPLE_CASES)
    for t,old in zip(doc['trials'],ref['trials'],strict=True):
        reference(parent,vision/(t['case']+'_tip'),i)
        assert all(t[k]==old[k] for k in ('case','station','slot','imposed_disturbance','shelf_from_world'))
        v=t['active_view']
        if 'entry_deg' in v:
            assert (v['entry_deg'],v['tilt_deg'],v['setback_m'])==entry_settings(t['case'])
        assert v['arm_commands']==0 and not v.get('closure_commands') and not v.get('motion_authorized')
        print(i,t['case'],v['status'],v.get('reason'),flush=True)


if __name__=='__main__':
    here=Path(__file__).resolve().parent
    validate(here.parent)
    if band()==.060:
        verify_floor(here.parent)
    if entry_settings()[0]==56:
        verify_tilt(here.parent)
    if entry_settings()[0]==56.5:
        if not __debug__:
            raise RuntimeError('assertions required')
        verify_half(here.parent)
    if sys.argv[1:]==['--check']:
        sys.exit()
    if (here!=Path.cwd() or sys.argv[1]!='29' or sys.argv[4:-1]!=['--cases',*COUPLE_CASES,'--can-planner-screen']):
        raise ValueError('unexpected long planner invocation')
    for i in range(len(FIXTURES)):
        dest=here/f'fixture_{i}'
        dest.mkdir()
        with (dest/'trial.log').open('xb') as log:
            subprocess.run([sys.executable,'-Bu',here/'stock_contact_audit.py',*sys.argv[1:],
                            '--long-fixture',str(i)],cwd=dest,stdout=log,stderr=subprocess.STDOUT,
                           check=True,timeout=1800)
        review(here.parent,dest/'vision',i)
