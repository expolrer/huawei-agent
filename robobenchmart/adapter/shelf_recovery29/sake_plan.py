"""Select one visual grasp configuration across the three clear archived falls."""
import json
from audit_multi_pose import checked,sources
from audit_fine_scores import stages
from long_tilt_screen import bilateral

CASES=(1,0,3)
GRID=[(a,s) for a in (56.25,56.5) for s in (.025125,.025375,.025625)]
DEPTH_GRID=[(a,s) for a in (56.25,56.5) for s in (.0245,.024,.0235)]
TRANSITION_GRID=[(a,s) for a in (55.75,56) for s in (.024875,.025,.025125)]


def choose(lines, *, deeper=False, transition=False):
    if deeper and transition:
        raise ValueError('conflicting sake grids')
    cases,grid=((0,1,3),DEPTH_GRID) if deeper else (CASES,GRID)
    if transition:
        grid=TRANSITION_GRID
    if len(lines)!=21 or lines[-1]!=b'complete':
        raise ValueError('incomplete sake grid')
    if (deeper or transition) and json.loads(lines[0])!=dict(rows=15,motion_authorized=False,
            source='18ddfe474f9e2d8f0cc58d889f1611d0a04e4aa18d024a98dbf172fb280b581f'):
        raise ValueError('changed sake source')
    plan=json.loads(lines[1])
    if plan!=dict(case='SakeBottle',grid=list(map(list,grid)),tilt=-5,fixtures=list(cases)):
        raise ValueError('changed grid')
    scores={key:[] for key in grid}
    for (i,key),line in zip(((i,key) for i in cases for key in grid),lines[2:-1],strict=True):
        r=json.loads(line)
        if (r['case']!='SakeBottle' or r['index']!=i or (r['angle'],r['setback'])!=key
                or r['tilt']!=-5 or r['height']!=.060 or r['motion_authorized'] is not False):
            raise ValueError('changed probe')
        if 'sides' in r and bilateral(r['paths']) and stages(r)=={1:{},-1:{}}:
            fields=('arm_mm','payload_mm','exit_mm') if deeper or transition else ('arm_mm',)
            scores[key].append(min(v[f] for v in r['sides'].values() for f in fields))
    joint={k:min(v) for k,v in scores.items() if len(v)==len(CASES)}
    if not joint:
        raise ValueError('no common sake configuration')
    return max(joint,key=joint.get),joint


def verify(parent,digest, *, deeper=False, transition=False):
    if not __debug__:
        raise ValueError('assertions required')
    ref=parent/'longSplitPlan29.tvwEx5OA'
    sources(ref,'699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4')
    for i,key in zip(CASES,('b393f8430e2cc6f78dc6ae0b342e0aaa79fbd9c04b98d8ccff3b6862cff7036f',
                           'bca6977565b5a2f3c869f581ea132d028c88aacecbfd44eff34ccf98bf563f5c',
                           '1bf60d74584fca1d2b12f7eda6c4e760830c34e9de48bf8bdc99e62a73096998'),strict=True):
        doc=json.loads(checked(ref/f'fixture_{i}/vision/full_shelf_visual_readback.json',key))
        t,=[t for t in doc['trials'] if t['case']=='SakeBottle']
        assert t['disturbance_source']=='external_impulse' and t['fixture_audit_only']['index']==i
        assert doc['loaded_product_actors']==108 and doc['row_gap3']['counts']==[36]*3
    if transition:
        if deeper:
            raise ValueError('conflicting sake grids')
        folder=parent/'sakeTransition29.AAGsIU3B'
        sources(folder,'edc7460c2d1ee0c70fd0fe61cb72a8fa60f76142c7774b96ffd6761e52d213bb')
        return choose(checked(folder/'screen.log',digest).splitlines(),transition=True)
    if deeper:
        folder=parent/'sakeDepth29.rGHklOhZ'
        sources(folder,'65efa7d36eb6af9c87f217747bfd101604f32c7227180d630de52b6c7e46b978')
        return choose(checked(folder/'screen.log',digest).splitlines(),deeper=True)
    folder=parent/'sakeMid29.zS2qN8kR'
    sources(folder,'0b2b5e2021df7388d9904847b7fd6e8f24cc1901070908d49dcd52e550ff7d8b')
    return choose(checked(folder/'screen.log',digest).splitlines())
