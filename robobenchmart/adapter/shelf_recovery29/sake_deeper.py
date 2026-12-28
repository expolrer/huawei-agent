"""Offline transfer across clear sake or pear falls. No arm execution."""
from pathlib import Path
import sys
import json

here=Path(__file__).resolve().parent
parent=here.parent
src=parent/'longSplitPlan29.tvwEx5OA'
sys.path.insert(1,str(src))
from audit_multi_pose import checked,sources
from long_tilt_screen import inputs,schedule,bilateral
from long_visual_probe import screen_visual
from audit_can_arm import evaluate_arm
from audit_long_bands import sides
from audit_fine_scores import stages
from recovery import Rejected


def main():
    sources(src,'699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4')
    deep=sys.argv[2:]==['--pear-deep']
    pear=deep or sys.argv[2:]==['--pear']
    shallow=sys.argv[2:]==['--shallow']
    case='PearCiderBottle' if pear else 'SakeBottle'
    raw=checked(src/f'fixture_{int(pear)}/vision/full_shelf_visual_readback.json',
                'b393f8430e2cc6f78dc6ae0b342e0aaa79fbd9c04b98d8ccff3b6862cff7036f' if pear else
                'bca6977565b5a2f3c869f581ea132d028c88aacecbfd44eff34ccf98bf563f5c')
    old,=[t['active_view'] for t in json.loads(raw)['trials'] if t['case']==case]
    assert old['setback_m']==(.025 if pear else .02525) and len(old['routes'])==2
    for _,_,_,r in old['routes']:
        c=r['pad_checks'][-1]['first_conflict']
        assert r['status']=='rejected' and c['depth_m']>.003 and c['palm_m'][2]>(.020 if pear else .026)
    rows=[r for r in schedule(parent) if r['eligible'] and r['case']==case]
    assert sorted(r['index'] for r in rows)==([0,1] if pear else [0,1,3])
    grid=[(a,s) for a in (56.75,57,57.25) for s in (.025,.02475)]
    if pear:
        rows.sort(key=lambda r:-r['index'])
        grid=[(a,s) for a in (56.5,56.25,56.75) for s in (.02475,.0245)]
        if deep:
            trial=parent/'pearPlan1Group29.cT8GnhB9'
            sources(trial,'808c9213f43034d16d26cad795d71afa203e669ef127a88f705b58f8af4e009d')
            doc=json.loads(checked(trial/'vision/full_shelf_visual_readback.json',
                'd13e5ea83a345dbc3a874b635b9ab57abc16d66bedff0f82a9003b9e478515c5'))
            view,=[t['active_view'] for t in doc['trials'] if t['case']==case]
            assert [r[3]['status'] for r in view['routes']]==['rejected']*2
            grid=[(a,s) for a in (56.5,56.25) for s in (.023,.0225,.02325)]
    tilt=-6
    if shallow:
        tilt=-4
        grid=[(56,s) for s in (.02525,.0255,.02575)]
        ref=parent/'longInset29.N7kWLJhA'
        sources(ref,'a231a912484dbd86041597c955a44594e54d4764d64695ab82d4dc2e5c3abec8')
        lines=checked(ref/'screen.log','5878c46b05f84ad8de1a67dbea88387481053a933f9676a81b234f467726d24d').splitlines()
        assert lines[-1]==b'complete'
        baseline=[r for r in map(json.loads,lines[2:-1]) if r['angle']==56 and r['tilt']==tilt]
        assert [(r['angle'],r['setback']) for r in baseline]==grid
        for r in baseline:
            assert (r['case'],r['index'],r['height'])==(case,1,.060)
            assert bilateral(r['paths']) and stages(r)=={1:{},-1:{}}
        rows=[r for r in rows if r['index']!=1]
    transition=sys.argv[2:]==['--sake-transition']
    if transition or sys.argv[2:]==['--sake-depth']:
        assert Path(screen_visual.__code__.co_filename).resolve()==here/'long_visual_probe.py'
        assert Path(evaluate_arm.__code__.co_filename).resolve()==here/'audit_can_arm.py'
        for name,digest in [('sakePlan0Group29.hqqOXOkk','02b47da48f3db78d0141aa11baaa9046973ca4e9cd0179587a0e0226423f8111'),
                            ('sakePlan3Group29.s6bf4Y4D','bb510f2ed00630384ba5f6cf4e9332ece69962c4fe62ac36434bdba942f0cc22')]:
            sources(parent/name,'11304bf5976d1293093e0c7b5e04d4a3c0439db3c8d0ab686941b1ca97575725')
            doc=json.loads(checked(parent/name/'vision/full_shelf_visual_readback.json',digest))
            v,=[t['active_view'] for t in doc['trials'] if t['case']==case]
            assert (v['entry_deg'],v['tilt_deg'],v['setback_m'])==(56.25,-5,.025375)
            for route,offset in zip(v['routes'],(1,-1),strict=True):
                pad=route[3]['pad_checks'][-1]
                assert pad['offset_mm']==offset and pad['status']=='rejected'
                assert pad['first_conflict']['palm_m'][2]>.026 and pad['max_depth_m']>.003
        tilt=-5
        grid=[(a,s) for a in (56.25,56.5) for s in (.0245,.024,.0235)]
        rows.sort(key=lambda r:r['index'])
        if transition:
            import hashlib
            previous=parent/'sakeDepth29.rGHklOhZ'
            sources(previous,'65efa7d36eb6af9c87f217747bfd101604f32c7227180d630de52b6c7e46b978')
            lines=(previous/'screen.log').read_bytes().splitlines(keepends=True)
            assert hashlib.sha256(b''.join(lines[:13])).hexdigest()=='ccc82aa91c2f73ab19ae26f0acdafcdb0578872691379eefc915582f851a5b15'
            for raw,key in zip(lines[8:13],grid[:5],strict=True):
                r=json.loads(raw)
                assert (r['index'],r['angle'],r['setback'])==(1,*key)
                assert all(stages(r)[side] for side in (-1,1))
            if sys.argv[1]=='--offline':
                assert len(lines)==21 and lines[-1].strip()==b'complete'
                assert all(stages(json.loads(lines[13]))[side] for side in (-1,1))
            grid=[(a,s) for a in (55.75,56) for s in (.024875,.025,.025125)]
            rows.sort(key=lambda r:r['index']!=1)
    if sys.argv[2:]==['--mid']:
        steep=checked(parent/'sakeDeeper29.kVWu0p13/screen.log',
            '35348dd46d6fcb229efb468717dd3a62b96d4ac409050e02062e45548396743a').splitlines()
        flat=checked(parent/'sakeShallow29.CXPWiJqh/screen.log',
            'd855a4b8d343e9d738ec28f36721d606c9b57c49b1781ac1f9e57451fad28e97').splitlines()
        assert steep[-1]==flat[-1]==b'complete'
        assert all(stages(json.loads(l))!={1:{},-1:{}} for l in steep[8:14])
        assert all(not bilateral(json.loads(l)['paths']) for l in flat[2:5])
        tilt=-5
        grid=[(a,s) for a in (56.25,56.5) for s in (.025125,.025375,.025625)]
        rows.sort(key=lambda r:r['index']!=1)
    print(json.dumps(dict(case=case,grid=grid,tilt=tilt,fixtures=[r['index'] for r in rows])),flush=True)
    if sys.argv[1]=='--check':
        return
    for row in rows:
        folder,assets,t,obs=inputs(parent,row)
        for a,s in grid:
            r=dict(case=t['case'],index=row['index'],angle=a,setback=s,height=.060,
                   tilt=tilt,motion_authorized=False)
            try:
                r['paths']=screen_visual(folder,t,*obs,.060,a,s,tilt=tilt,dense=True)
                if bilateral(r['paths']):
                    for key,lift in [('entry',False),('exit','outward_exit')]:
                        r[key]=evaluate_arm(folder,assets,t,*obs,fine=True,transfer=True,
                            long_neck=f'entry{a}',setback=s,lift=lift,band_height=.060,neck_tilt=tilt)
                    r=json.loads(json.dumps(r,allow_nan=False))
                    r['sides']=sides(r)
                    r['failures']=stages(json.loads(json.dumps(r)))
            except Rejected as exc:
                r['rejection']=str(exc)
            print(json.dumps(r,allow_nan=False),flush=True)
    print('complete',flush=True)


if __name__=='__main__':
    if not __debug__ or Path.cwd()!=here or sys.argv[1:2] not in (['--check'],['--offline']) or sys.argv[2:] not in ([],['--pear'],['--pear-deep'],['--shallow'],['--mid'],['--sake-depth'],['--sake-transition']):
        raise RuntimeError('wrong invocation')
    main()
