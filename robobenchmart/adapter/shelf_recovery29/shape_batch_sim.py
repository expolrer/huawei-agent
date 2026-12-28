"""Stage isolated full-shelf transfer screens and proof-bound simulated entries."""
from pathlib import Path
import subprocess, sys, io, tarfile, hashlib

HERE=Path(__file__).resolve().parent
HOSTS={'29':('sim-node-a','/work/robot/robobenchmart-dexgraspvla','audits/recovery_v02','full_shelf_probe.lock','audits/recovery_v02/full_shelf_aligned_36.ldGv2BjX'),
       '96':('operator@192.0.2.60','/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96','runs_96','.recovery_gpu.lock','runs_96/align.4otWrxVl')}

def shard():
    from shared_wall_batch import EXPLICIT_CASES
    cans=[x for x in EXPLICIT_CASES if x.endswith('Can') or x in ('MonsterEnergyDrink','lit')]
    bottles=[x for x in EXPLICIT_CASES if x not in cans]
    result={'96':cans+bottles[18:], '29':bottles[:18]}
    assert len(set(sum(result.values(),[])))==36 and all(len(v)==18 for v in result.values())
    return result

def short_cases(doc,expected):
    trials=doc['trials']
    if doc['loaded_product_actors']!=108 or sorted(t['case'] for t in trials)!=sorted(expected):
        raise ValueError('incomplete full-shelf screen')
    if any('error' in t or t['active_view']['arm_commands']!=0 for t in trials):
        raise ValueError('invalid passive trial')
    return [t['case'] for t in trials if t['active_view'].get('reason')=='no outer barrel band']

def turn_cases(vision):
    import json
    doc=json.loads((vision/'full_shelf_visual_readback.json').read_bytes())
    expected={'MineralWater','SpritePETProxy','AmberLagerBottle','PearCiderBottle',
              'LemonTeaPET','PlumWineBottle','SakeBottle'}
    if (doc['loaded_product_actors']!=108 or len(doc['trials'])!=7
            or {t['case'] for t in doc['trials']}!=expected):
        raise ValueError('incomplete bottle screen')
    for trial in doc['trials']:
        view=trial['active_view']
        if view['arm_commands']!=0 or view.get('sweep_status')!='rejected':
            continue
        folder=vision/(trial['case']+'_tip')
        audit=json.loads((folder/'tip_sweep.json').read_bytes())
        if (audit.get('phase')!='right_in_aisle'
                or audit.get('reason')!='loaded segment outside checked branch'):
            continue
        plan=json.loads((folder/'dry_grasp.json').read_bytes())
        preview=plan['candidates'][plan['checked_recipe']['candidate_index']]['carry_preview']
        if 32<=len(preview['prefix_arm_paths_rad'][-1])<=62:
            yield trial['case']


def audit_cases(doc):
    expected=['MineralWater','AmberLagerBottle','PearCiderBottle','SakeBottle']
    trials=doc['trials']
    if doc['loaded_product_actors']!=108 or [t['case'] for t in trials]!=expected:
        raise ValueError('incomplete turn screen')
    cases=[]
    for t in trials:
        v=t['active_view']
        if 'error' in t or v['arm_commands']!=0 or v['fixture']!='synthetic_rest' or v['motion_authorized'] is not False:
            raise ValueError('not a passive turn screen')
        if (t['case']!='MineralWater' and v['status']=='grasp_and_hover_geometry_checked'
                and v.get('sweep_status')=='interpolated_hover_geometry_verified'):
            cases.append(t['case'])
    return cases


EMPTY_SOURCES={
    ('96','AppleJuicePET'):'singleGeometryAppleJuicePET96.vvcFXVSQ',
    ('29','lit'):'shapeArmGrid29.VLNjI2pz',
    ('29','YogurtDrinkBottle'):'singleGeometryYogurtDrinkBottle29.K5uXcjAO',
    ('29','MilkCoffeeCan'):'singleGeometryMilkCoffeeCan29.uBINzMlB',
    ('96','GrapefruitSodaCan'):'shapeArmGrid96.lGUzlTxm',
    ('96','BerryEnergyCan'):'shapeArmRing96.qO12Bepo',
}
EMPTY_REPLAYS={
    ('96','AppleJuicePET'):'emptyAppleJuicePET96.ygICjOp7',
    ('96','GrapefruitSodaCan'):'emptyGrapefruitSodaCan96.NBAztQo0',
    ('96','BerryEnergyCan'):'emptyBerryEnergyCan96.XHS5eHpM',
    ('29','YogurtDrinkBottle'):'emptyYogurtDrinkBottle29.bJeyLVE4',
    ('29','lit'):'shapeEmptyGrid29.Gm5xf6M3',
    ('29','MilkCoffeeCan'):'emptyMilkCoffeeCan29.k8RpoZGe',
}

def start(host, follow=False, register=False, resume96=False, split=False, donor=False, turns=False, entry=None, close=None,lift=None,compensate=None,full_lift=None,carry=None,audit_turns=False,turn_trim=None,hover=None,empty=None,stereo_hover=None,touch=None,stationary=None,pad_preview=None,level_water=False,continuous_touch=None,sake_seat=False):
    if sake_seat:
        if host!='29':raise ValueError('29 only')
        hover={'pear':'PearCiderBottle','pear_ring':'PearCiderBottle','pear_ring_seat':'PearCiderBottle','amber_level':'AmberLagerBottle',
               'amber_preview':'AmberLagerBottle','amber_seat':'AmberLagerBottle','ring_preview':'SakeBottle','ring_seat':'SakeBottle',True:'SakeBottle'}[sake_seat]
    if level_water:
        stereo_hover="MineralWater"
    target,root,parent,lock,station=HOSTS[host]
    if audit_turns:
        turns=True
    cases=' '.join(shard()[host])
    if follow and host!='96': raise ValueError('wrong shard')
    prefix='shortBands' if follow else 'shapeTransfer'
    if donor:
        if host!='96': raise ValueError('wrong can shard')
        prefix='donorBands'
        cases='GingerAleCan CherrySodaCan GrapeSodaCan MilkCoffeeCan WheatBeerCan DryAppleCiderCan'
        if donor=='inset':
            prefix='insetBands'
            cases=cases.replace(' MilkCoffeeCan','')
        elif isinstance(donor,tuple):
            if donor[0] not in cases.split(): raise ValueError('unknown can')
            prefix={1:'fanBands',2:'visibleBands',3:'aisleBands',4:'jawProbe'}[len(donor)]+donor[0]
            cases=donor[0]
        elif isinstance(donor,str):
            if donor not in cases.split(): raise ValueError("unknown can")
            prefix='padDepth'+donor
            cases=donor
    if resume96:
        if host!='96' or follow or register: raise ValueError('wrong continuation')
        prefix='remainingBands'
        cases='GenericRedWineBottle DuffBeerCan WheatBeerCan DryAppleCiderCan LemonRadlerCan GingerAleCan CherrySodaCan GrapeSodaCan MilkCoffeeCan'
        if not set(cases.split())<=set(shard()[host]): raise ValueError('wrong cases')
    if split or turns:
        register=True
    if register:
        from shape_skill import library
        from bottle_registration import missing_candidates
        if (host!='29' and not split) or follow: raise ValueError('wrong bottle shard')
        names=[name for name,rows in missing_candidates(library()) if rows and name in shard()['29']]
        if len(names)!=7: raise ValueError('changed bottle profile list')
        cases=' '.join(names)
        prefix='shoulderBands'
        if split:
            prefix='auditSplitTurn'
            cases='MineralWater'
        if turns:
            prefix='auditedTurns' if audit_turns else 'registeredTurns'
            cases='$cases'
    planner='"$root/recovery_full_shelf.Je35cnRJ/frozen_fixture/frame_consistent_planner.py"'
    flags='--centered-rest-survey --rest-facet --rest-screen '+planner
    env='export SIM_SHAPE_PROPOSALS=1 SIM_RECOVERED_TEMPLATES_ONLY=1 SIM_CENTERED_REST_GEOMETRY=1 SIM_REST_LEVEL=1 SIM_REST_CONTINUOUS=1'
    if stereo_hover:
        hover=stereo_hover
    if donor=='inset':
        env+=' SIM_INSET_DONOR=1'
    elif isinstance(donor,tuple):
        env+=' SIM_DRY_FAN=1'
        if len(donor)>=2:
            env+=' SIM_VISIBLE_ENDS=1'
        if len(donor)>=3:
            env+=' SIM_DRY_AISLE=1'
        if len(donor)==4:
            env+=' SIM_DRY_JAW_PROBE=1'
            if donor[0]=='WheatBeerCan':
                env+=f' SIM_APERTURE_SWEEP=1 SIM_SYNC_WHEAT="$root/{parent}/offsetCarryWheatBeerCan96.qK2pZ1RI/vision/WheatBeerCan_tip/dry_grasp.json"'
                env+=f' SIM_WHEAT_DENSE="$root/{parent}/syncSweepWheatBeerCan96.anLQUavX/vision/WheatBeerCan_tip/dry_grasp.json"'
                env+=f' SIM_WHEAT_READBACK="$root/{parent}/jawCalibration96.EfXtCH3q/vision/WheatBeerCan_tip/calibration.json"'
                prefix='boundedSweep'+donor[0]
            elif donor[0] in ('CherrySodaCan','GrapeSodaCan'):
                env+=' SIM_DRY_COMPACT=1 SIM_INNER_PAD_BAND=1 SIM_APERTURE_SWEEP=1 SIM_PAD_EDGE48=1'
                prefix='padEdge48'+donor[0]
                if donor[-1]=='axial':
                    env+=' SIM_PAD_AXIAL48=1'
                    prefix='padAxial48'+donor[0]
            elif donor[0]=='DryAppleCiderCan':
                env+=' SIM_DRY_COMPACT=1 SIM_COMPACT_TILT=1 SIM_APERTURE_SWEEP=1'
                prefix='compactTilt'+donor[0]
            elif donor[0]=='GingerAleCan':
                env+=' SIM_DRY_TILT=1 SIM_APERTURE_SWEEP=1'
                prefix='tiltJaw'+donor[0]
            else:
                env+=' SIM_DRY_COMPACT=1 SIM_APERTURE_SWEEP=1'
                prefix='midCompact'+donor[0]
    elif isinstance(donor,str):
        env+=' SIM_DRY_PAD_DEPTH=1'
    if hover:
        turn_trim=hover
    hover_sources={('96','MineralWater'):'registeredTurnTrim96.XYoq8w1r',
                   ('29','PearCiderBottle'):'registeredTurnTrim29.ETEv5yA1',
                   ('29','AmberLagerBottle'):'registeredTurnTrim29.5yjN4wCI',
                   ('29','SakeBottle'):'registeredTurnTrim29.B2r3ehVX'}
    trim_sources={('96','MineralWater'):'registeredCarry96.psx9gcO3',
                  ('29','PearCiderBottle'):'registeredCarry29.yXG2oZJ2',
                  ('29','AmberLagerBottle'):'registeredCarry29.K5QNNQmx',
                  ('29','SakeBottle'):'registeredCarry29.b4tikBlB'}
    if turn_trim:
        carry=turn_trim
    if carry:
        full_lift=carry
    if full_lift:
        compensate=full_lift
    if compensate:
        lift=compensate
    if lift:
        close=lift
    if close:
        reviewed={('96','MineralWater'):'registeredEntry96.KJfFpkP7',
                  ('29','SakeBottle'):'registeredEntry29.FY6rM2GT',
                  ('29','PearCiderBottle'):'registeredEntry29.kliJtlMo',
                  ('29','AmberLagerBottle'):'registeredEntry29.Rqu9aLIB'}
        grips={('96','MineralWater'):'registeredClose96.5C1t8RWc',
               ('29','PearCiderBottle'):'registeredClose29.umlSI64S',
               ('29','AmberLagerBottle'):'registeredClose29.CRSODtGd',
               ('29','SakeBottle'):'registeredClose29.rcMsU64X'}
        loads={('96','MineralWater'):'registeredLift96.GKfDXsAQ',
               ('29','PearCiderBottle'):'registeredLift29.n3OpxQSb',
               ('29','SakeBottle'):'registeredLift29.NcXJ7ZhK',
               ('29','AmberLagerBottle'):'registeredLift29.n7O4b5NX'}
        pilots={('96','MineralWater'):'registeredTrim96.hcAizNxk',
                ('29','PearCiderBottle'):'registeredTrim29.W4Uf0aZb',
                ('29','AmberLagerBottle'):'registeredTrim29.IdK7cbZ1',
                ('29','SakeBottle'):'registeredTrim29.pKudxTzC'}
        rises={('96','MineralWater'):'registeredRise96.6ncfzojq',
               ('29','PearCiderBottle'):'registeredRise29.GBGHwuMt',
               ('29','AmberLagerBottle'):'registeredRise29.ya6k2KTN',
               ('29','SakeBottle'):'registeredRise29.eBreKk0t'}
        if ((host,close) not in reviewed or entry or (lift and (host,close) not in grips)
                or (compensate and (host,close) not in loads)
                or (full_lift and (host,close) not in pilots)
                or (carry and (host,close) not in rises)
                or (turn_trim and (host,close) not in trim_sources)
                or (hover and (host,close) not in hover_sources)
                or (stereo_hover and (host,close)!=('96','MineralWater'))):
            raise ValueError('no reviewed closure')
        entry=close
    if entry:
        from fallen_transfer import REGISTERED_ENTRY_PROOFS
        if (host,entry) not in REGISTERED_ENTRY_PROOFS or any((follow,register,resume96,split,donor,turns)):
            raise ValueError('no reviewed entry proof')
        previous={'96':'auditSplitTurn96.vN9K3tJK','29':'auditedTurns29.sOzm0v9N'}[host]
        prefix='registeredEntry'
        cases=entry
        flags=f'--rest-entry {planner} "$root/{parent}/{previous}/vision/{entry}_tip/dry_grasp.json"'
        env='export SIM_SHAPE_WRIST=1 CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1'
        if close:
            prefix='registeredClose'
            flags+=f' --rest-close "$root/{parent}/{reviewed[host,close]}/vision/full_shelf_visual_readback.json"'
            if lift:
                prefix='registeredLift'
                flags+=f' --rest-lift "$root/{parent}/{grips[host,close]}/vision/full_shelf_visual_readback.json"'
                if compensate:
                    prefix='registeredTrim'
                    env+=f' SIM_ENCODER_LOAD_REPLAY="$root/{parent}/{loads[host,close]}/vision/full_shelf_visual_readback.json"'
                    if full_lift:
                        prefix='registeredRise'
                        env+=f' SIM_REST_ENCODER_PILOT="$root/{parent}/{pilots[host,close]}/vision/full_shelf_visual_readback.json"'
                        if carry:
                            prefix='registeredCarry'
                            env+=f' SIM_REST_CARRY="$root/{parent}/{rises[host,close]}/vision/full_shelf_visual_readback.json"'
                            if turn_trim:
                                prefix='registeredTurnTrim'
                                env+=f' SIM_TURN_RESIDUAL="$root/{parent}/{trim_sources[host,close]}/vision/full_shelf_visual_readback.json"'
                                if hover:
                                    prefix='registeredHover'
                                    if host=='29' and hover in ('SakeBottle','AmberLagerBottle','PearCiderBottle'):
                                        prefix='hoverStereoAudit'
                                        env+=' SIM_LANDING_DETAIL=1 SIM_LEVEL_STEREO_DETAIL=1 SIM_HOVER_WITNESS=1'
                                        if hover in ('SakeBottle','AmberLagerBottle'):
                                            prefix='hoverSeatScreen'
                                            env+=' SIM_HOVER_JOINT_REFIT=1 SIM_BOTTLE_HOVER_SCREEN=1'
                                            if hover=='SakeBottle' and sake_seat in ('ring_preview','ring_seat'):
                                                prefix='sakeRingPreview'
                                                env+=' SIM_SAKE_RING="$root/shelf_recovery_assets_v01/shelf/scene/bottles/SakeBottle.glb"'
                                                if sake_seat=='ring_seat':
                                                    prefix='sakeRingSeat'
                                                    env+=f' CONTACT_ENCODER_UNLOAD=1 SIM_SAKE_SEAT="$root/{parent}/sakeRingPreview29.EAhTkqkh/vision/full_shelf_visual_readback.json"'
                                            elif hover=='SakeBottle' and sake_seat:
                                                prefix='sakeSeat'
                                                env+=f' CONTACT_ENCODER_UNLOAD=1 SIM_SAKE_SEAT="$root/{parent}/hoverSeatScreen29.7ySLPO79/vision/full_shelf_visual_readback.json"'
                                            if hover=='AmberLagerBottle':
                                                prefix='hoverLevelPreview'
                                                env+=f' SIM_HOVER_LEVEL_PREVIEW="$root/{parent}/hoverSeatScreen29.7zf4eoHw/vision/full_shelf_visual_readback.json"'
                                                if sake_seat in ('amber_level','amber_preview','amber_seat'):
                                                    prefix='amberLevel'
                                                    env+=f' SIM_AMBER_LEVEL="$root/{parent}/hoverLevelPreview29.Gt1CKGpl/vision/full_shelf_visual_readback.json"'
                                                    if sake_seat in ('amber_preview','amber_seat'):
                                                        prefix='amberSeatPreview'
                                                        env+=f' SIM_AMBER_PREVIEW="$root/{parent}/amberLevel29.NM1XlEcc/vision/full_shelf_visual_readback.json"'
                                                        if sake_seat=='amber_seat':
                                                            prefix='amberSeat'
                                                            env+=f' CONTACT_ENCODER_UNLOAD=1 SIM_AMBER_SEAT="$root/{parent}/amberSeatPreview29.Mmp1BD1O/vision/full_shelf_visual_readback.json"'
                                        if hover=='PearCiderBottle':
                                            prefix='hoverBinScreen'
                                            env+=' SIM_HOVER_JOINT_REFIT=1 SIM_BOTTLE_HOVER_SCREEN=1'
                                            if sake_seat in ('pear_ring','pear_ring_seat'):
                                                prefix='pearRingPreview'
                                                env+=' SIM_PEAR_RING="$root/shelf_recovery_assets_v01/shelf/scene/bottles/PearCiderBottle.glb"'
                                                if sake_seat=='pear_ring_seat':
                                                    prefix='pearRingSeat'
                                                    env+=f' CONTACT_ENCODER_UNLOAD=1 SIM_PEAR_SEAT="$root/{parent}/pearRingPreview29.JTP4904H/vision/full_shelf_visual_readback.json"'
                                            else:
                                                env+=' SIM_HOVER_BIN_CENTER=1'
                                            env+=' SIM_AISLE_DETAIL=1 SIM_HOVER_RASTER=1'
                                            if sake_seat=='pear':
                                                prefix='pearSeat'
                                                env+=f' CONTACT_ENCODER_UNLOAD=1 SIM_PEAR_SEAT="$root/{parent}/hoverBinScreen29.2ViebC0O/vision/full_shelf_visual_readback.json"'
                                    env+=f' SIM_REST_RETURN="$root/{parent}/{hover_sources[host,close]}/vision/full_shelf_visual_readback.json"'
                                    if stereo_hover:
                                        prefix='pairedLevel'
                                        env+=f' SIM_LANDING_DETAIL=1 SIM_LEVEL_STEREO_DETAIL=1 SIM_PAIRED_BOTTLE_SCREEN=1 SIM_REGISTERED_HOVER_REFERENCE="$root/{parent}/registeredStereo96.axxx5oPN/vision/full_shelf_visual_readback.json"'
    if level_water:
        prefix="waterLevel"
        env+=f' SIM_REGISTERED_LEVEL_PROOF="$root/{parent}/pairedLevel96.hwvuFMBc/vision/full_shelf_visual_readback.json"'
        if level_water=="seat":
            prefix="waterSeat"
            env+=f' CONTACT_ENCODER_UNLOAD=1 SIM_WATER_SEAT="$root/{parent}/waterLevel96.MQLmKXjB/vision/full_shelf_visual_readback.json"'
    if pad_preview:
        from support_tip_screen import BRUSH_PROFILES
        late=(host,pad_preview)==('96','GrapefruitSodaCan-late')
        pivot=late or (pad_preview.endswith('-pivot') and pad_preview[:-6] in BRUSH_PROFILES)
        slide=pad_preview.endswith('-slide') and pad_preview[:-6] in BRUSH_PROFILES
        if not slide and not pivot and pad_preview not in BRUSH_PROFILES and (host!='29' or pad_preview not in ('lit','lit-aisle','lit-curve','lit-stop','lit-gap')):
            raise ValueError("unreviewed proxy scene")
        touch=pad_preview.split('-')[0]
    if continuous_touch:
        baseline={("29","MilkCoffeeCan"):"firstTouchMilkCoffeeCan29.xc2cmuNj",
                  ("96","GrapefruitSodaCan"):"firstTouchGrapefruitSodaCan96.55HbRJmC"}[host,continuous_touch]
        touch=continuous_touch
    if touch:
        from shared_wall_batch import EMPTY_TOUCH_RECEIPTS
        if (host,touch) not in EMPTY_TOUCH_RECEIPTS or (host,touch) not in EMPTY_REPLAYS:
            raise ValueError("empty round trip not reviewed")
        empty=touch
    if empty:
        if (host,empty) not in EMPTY_SOURCES or any((entry,register,follow,donor,resume96,turns)):
            raise ValueError('expected one reviewed stationary geometry case')
        cases=empty
        prefix='empty'+empty
        source=EMPTY_SOURCES[host,empty]
        flags=f'--screen-planner {planner} --empty-shoulder "$root/{parent}/{source}/vision/full_shelf_visual_readback.json"'
        env='export CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1'
        if touch:
            prefix='firstTouch'+touch
            receipt=EMPTY_REPLAYS[host,touch]
            flags+=f' --first-touch-proof "$root/{parent}/{receipt}/vision/full_shelf_visual_readback.json"'
            if pad_preview:
                prefix='padPreview'+pad_preview
                env+=' CONTACT_PAD_CYCLE=1 CONTACT_PAD_CONTINUOUS=1 CONTACT_PAD_HIGH=1'
                if pad_preview=='lit-gap':
                    env+=' SIM_PAD_GEOMETRY=1'
                elif slide:
                    env+=' SIM_PAD_PROFILE=1 SIM_PAD_AISLE_EXIT=1 SIM_SLIDE_SCREEN=1'
                elif pivot:
                    env+=' SIM_PAD_PROFILE=1 SIM_PAD_CURVE=1 SIM_PAD_AISLE_EXIT=1 SIM_PAD_PIVOT_ARC=1'
                    if late:
                        env+=' SIM_PAD_LATE_BEND=1 SIM_PAD_GEOMETRY=1'
                elif pad_preview in BRUSH_PROFILES:
                    env+=' SIM_PAD_PROFILE=1 SIM_PAD_AISLE_EXIT=1'
                elif pad_preview=='lit-curve':
                    env+=' SIM_PAD_CURVE=1 SIM_PAD_AISLE_EXIT=1'
                elif pad_preview=='lit-aisle':
                    env+=' SIM_PAD_AISLE_EXIT=1'
            else:
                env+=' SIM_SHAPE_PROPOSALS=1 SIM_POST_TOUCH_OPEN=1 SIM_SHAPE_WRIST=1'
                if continuous_touch:
                    prefix='continuousTouch'+touch
                    env+=f' SIM_CONTINUOUS_TOUCH_RECEIPT="$root/{parent}/{baseline}/vision/full_shelf_visual_readback.json"'
    if stationary in ('long-planner','long-sixty','long-tilt','long-half','long-split'):
        from multi_pose_survey import COUPLE_CASES
        if host!='29': raise ValueError('29 only')
        cases=' '.join(COUPLE_CASES)
        flags=f'--can-planner-screen {planner}'
        prefix='longPlanner'
        env='export CONTACT_POSTHOC_GEOMETRY=1'
        if stationary in ('long-sixty','long-tilt','long-half','long-split'):
            prefix='longSixty'
            env+=' SIM_LONG_BAND_MM=60'
            if stationary=='long-tilt':
                prefix='longTiltPlan'
                env+=' SIM_LONG_ENTRY=tilt56'
            elif stationary=='long-half':
                prefix='longHalfPlan'
                env+=' SIM_LONG_ENTRY=dense565'
            elif stationary=='long-split':
                prefix='longSplitPlan'
                env+=' SIM_LONG_ENTRY=split565'
    elif stationary in ('berry-aperture','berry-sweep','berry-open','berry-slow','berry-slow-sweep','berry-reverse') or (stationary and stationary.startswith('berry-slow-open:')):
        if host!='29': raise ValueError('29 only')
        cases='BerryEnergyCan'
        prefix='berryAperture'
        env='export CONTACT_POSTHOC_GEOMETRY=1'
        flags=f'--can-planner-screen {planner} --berry-screen 0 --berry-aperture'
        if stationary=='berry-reverse':
            prefix='berryReverse'
            env+=' SIM_BERRY_SLOW=1 SIM_BERRY_REVERSE=1'
            flags+=' --berry-sweep --berry-open-digest a3fafd8f10c6dbb84baa258879577209987b4009004dd561ad8931cff8b88e36'
        if stationary.startswith('berry-slow-open:'):
            digest=stationary.split(':',1)[1]
            if len(digest)!=64 or any(x not in '0123456789abcdef' for x in digest):
                raise ValueError('expected slow sweep SHA256')
            prefix='berrySlowOpen'
            env+=' SIM_BERRY_SLOW=1'
            flags+=f' --berry-sweep --berry-open-digest {digest}'
        if stationary in ('berry-slow','berry-slow-sweep'):
            prefix='berrySlow'
            env+=' SIM_BERRY_SLOW=1'
            if stationary=='berry-slow-sweep':
                prefix+='Sweep'
                flags+=' --berry-sweep'
        if stationary in ('berry-sweep','berry-open'):
            prefix='berrySweep'
            flags+=' --berry-sweep'
            if stationary=='berry-open':
                prefix='berryBridge'
                flags+=' --berry-open-digest 7a8dd828011ccf5ef7873a8c93a6d04218df7164ed12930dbbd9c6e3ff0bc4be'
    elif stationary in ('coffee-planner','berry-planner'):
        if host!='29': raise ValueError('29 only')
        cases='BlackCoffeeCan' if stationary=='coffee-planner' else 'BerryEnergyCan'
        prefix='coffeePlanner' if stationary=='coffee-planner' else 'berrySeries'
        flags=f'--can-planner-screen {planner}'
        env='' if stationary=='coffee-planner' else 'export CONTACT_POSTHOC_GEOMETRY=1'
    elif stationary in ('tonic-aperture','tonic-close','tonic-lift','tonic-preload') or (stationary and stationary.startswith(('tonic-sweep:','tonic-open:','tonic-rays:'))):
        if host!='29': raise ValueError('29 only')
        cases='TonicWaterCan'
        prefix='tonicAperture'
        flags=f'--tonic-aperture {planner}'
        if stationary in ('tonic-close','tonic-lift','tonic-preload'):
            prefix='tonicClose'
            flags+=' --tonic-changed-rays --tonic-close'
            flags+=' --tonic-sweep-digest e4563cdfedc133208dd77d9e88f8214a9ab1c1a8a454ac6293a5f80d97b35db1'
            flags+=' --tonic-open-digest fd4850ba34a5c690449814f72dbfdc7bcbb2296d0b5f5108cae0d4847808eaa7'
        elif stationary!='tonic-aperture':
            digest=stationary.split(':',1)[1]
            if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('invalid stationary SHA256')
            if stationary.startswith(('tonic-open:','tonic-rays:')):
                prefix='tonicOpen'
                if stationary.startswith('tonic-rays:'):
                    prefix='tonicRays'
                    flags+=' --tonic-changed-rays'
                flags+=' --tonic-sweep-digest e4563cdfedc133208dd77d9e88f8214a9ab1c1a8a454ac6293a5f80d97b35db1'
                flags+=f' --tonic-open-digest {digest}'
            else:
                prefix='tonicSweep'
                flags+=f' --tonic-sweep-digest {digest}'
        env='export CONTACT_PAD_AUDIT=1'
        if stationary in ('tonic-lift','tonic-preload'):
            prefix='tonicLift'
            env+=' SIM_TONIC_LIFT=1'
            if stationary=='tonic-preload':
                prefix='tonicPreload'
                env+=' SIM_TONIC_PRELOAD=1'
    elif stationary and stationary.startswith(('sake-mid:','sake-depth:','sake-transition:')):
        _,index,digest=stationary.split(':')
        if host!='29' or index not in ('0','1','3') or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('invalid sake planner fixture or proof')
        cases='SakeBottle'
        mode={'sake-depth':'sakeDepth','sake-mid':'sakeMid','sake-transition':'sakeTransition'}[stationary.split(':')[0]]
        prefix=('sakePlan' if mode=='sakeMid' else mode+'Plan')+index
        flags=f'--can-planner-screen {planner} --long-fixture {index}'
        env=f'export CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1 SIM_LONG_BAND_MM=60 SIM_LONG_ENTRY={mode} SIM_SAKE_PROOF='+digest
    elif stationary in ('pear-aperture-reverse','pear-aperture-reverse-close','pear-aperture-reverse-lift','pear-aperture-reverse-ramp','pear-aperture-reverse-firm','pear-aperture-reverse-ease','pear-aperture-reverse-balance','pear-aperture-reverse-pulse'):
        if host!='29': raise ValueError('29 only')
        pulse=stationary=='pear-aperture-reverse-pulse'
        balance=pulse or stationary=='pear-aperture-reverse-balance'
        if balance:
            stationary='pear-aperture-reverse-ease'
        cases='PearCiderBottle'
        prefix='pearReverse'
        flags=f'--can-planner-screen {planner} --long-fixture 0'
        env='export CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1 SIM_LONG_BAND_MM=60 SIM_LONG_ENTRY=pear2300 SIM_PEAR_APERTURE=1'
        env+=' SIM_PEAR_SLOW_SWEEP=9f701e84de744f5af8d4248820e2b1e28b32ba91039e4feb385a57258b18e857'
        env+=' SIM_PEAR_SLOW_OPEN=adf71c957b4725032f759d6a7ef9a6fcae31ee99a90ab4b3f95c495eebcb10da'
        env+=' SIM_PEAR_REVERSE=1'
        if stationary!='pear-aperture-reverse':
            prefix='pearReverseClose'
            env+=' SIM_PEAR_CLOSE=c6271dbdaaa4e1e4f9cf42616334345420e3b32d1b2d338f25cfd95023b2128a'
            if stationary!='pear-aperture-reverse-close':
                prefix='pearReverseLift'
                env+=' SIM_PEAR_LIFT=57ac599f303430f2c58625d85c63cdab4cd492aee1ff1e524161143eac828f0f'
                if stationary in ('pear-aperture-reverse-ramp','pear-aperture-reverse-firm','pear-aperture-reverse-ease'):
                    prefix='pearReverseRamp'
                    env+=' SIM_PEAR_REVERSE_RAMP=7be16afea576753caa6b7b96fb45f14b71d3c537c26eaf722478ed0a1e31cbf9'
                    if stationary in ('pear-aperture-reverse-firm','pear-aperture-reverse-ease'):
                        prefix='pearReverseFirm'
                        env+=' SIM_PEAR_REVERSE_FIRM=7fe3239dbac6b6e6888e5ae9e17dcc079b702302d606650b94705457d1262de9'
                        if stationary=='pear-aperture-reverse-ease':
                            prefix='pearReverseEase'
                            env+=' SIM_PEAR_REVERSE_EASE=84ba30db23fef216e8a7f0b12a58837180850a7d6d718bbc557db27fb13d80e4'
                            if balance:
                                prefix='pearReverseBalance'
                                env+=' SIM_PEAR_REVERSE_BALANCE=710de7041c628a0d874a6876609477b66366f868d196f07ccfe62213ffb53811'
                                if pulse:
                                    prefix='pearReversePulse'
                                    env+=' SIM_PEAR_REVERSE_PULSE=fa374f4cff168c1e67c478df455efa052c5b603b7a039e8f476f733899b32a5c'
    elif stationary in ('pear-aperture-band75','pear-aperture-band75-slow','pear-aperture-band75-sweep',
                         'pear-aperture-band75-open','pear-aperture-band75-hold','pear-aperture-band75-lift',
                         'pear-aperture-band75-ease','pear-aperture-band75-phase','pear-aperture-band75-lead',
                         'pear-aperture-band75-static','pear-aperture-band75-dwell','pear-aperture-band75-lag',
                         'pear-aperture-band75-sync','pear-aperture-band75-cubic','pear-aperture-band75-side',
                         'pear-aperture-band75-rise','pear-aperture-band75-ramp','pear-aperture-band75-late',
                         'pear-aperture-band75-flex'):
        if host!='29': raise ValueError('29 only')
        static75=stationary=='pear-aperture-band75-static'
        lead75=stationary=='pear-aperture-band75-lead'
        dwell75=stationary=='pear-aperture-band75-dwell'
        lag75=stationary=='pear-aperture-band75-lag'
        sync75=stationary=='pear-aperture-band75-sync'
        rise75=stationary=='pear-aperture-band75-rise'
        flex75=stationary=='pear-aperture-band75-flex'
        late75=flex75 or stationary=='pear-aperture-band75-late'
        ramp75=late75 or stationary=='pear-aperture-band75-ramp'
        side75=rise75 or ramp75 or stationary=='pear-aperture-band75-side'
        cubic75=side75 or stationary=='pear-aperture-band75-cubic'
        phase75=lead75 or lag75 or sync75 or cubic75 or dwell75 or stationary=='pear-aperture-band75-phase'
        if phase75 or static75:
            stationary='pear-aperture-band75-ease'
        prefix='pear75Cal'
        flags=f'--can-planner-screen {planner} --long-fixture 0'
        env='export CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1 SIM_LONG_BAND_MM=75 SIM_LONG_ENTRY=pearBand75 SIM_PEAR75_STAGE=stationary'
        if stationary.endswith('-slow'):
            prefix='pear75Slow'
            env=env.replace('STAGE=stationary','STAGE=slow')
        elif stationary.endswith('-sweep'):
            prefix='pear75Sweep'
            env=env.replace('STAGE=stationary','STAGE=sweep')
        elif stationary.endswith(('-open','-hold','-lift','-ease')):
            prefix='pear75Open'
            env=env.replace('STAGE=stationary','STAGE=open')
            env+="""
proof=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_sweep; print(checked_sweep(Path.cwd().parent)["sha256"])')
test "${#proof}" = 64
export SIM_PEAR75_PROOF="$proof"
echo "verified 75 mm sweep: $proof"
"""
            if stationary.endswith(('-hold','-lift','-ease')):
                prefix='pear75Hold'
                env+="""
receipt=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_open; print(checked_open(Path.cwd().parent)["sha256"])')
test "${#receipt}" = 64
export SIM_PEAR75_HOLD="$receipt"
echo "verified 75 mm open: $receipt"
"""
                if stationary.endswith(('-lift','-ease')):
                    prefix='pear75Lift'
                    env+="""
lift=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_hold; print(checked_hold(Path.cwd().parent)["open_sha"])')
test "${#lift}" = 64
export SIM_PEAR75_LIFT="$lift"
echo "verified 75 mm hold: $lift"
"""
                    if stationary.endswith('-ease'):
                        prefix='pear75Ease'
                        env+="""
eased=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_departure_stop; print(checked_departure_stop(Path.cwd().parent))')
test "${#eased}" = 64
export SIM_PEAR75_EASE="$eased"
echo "verified 75 mm deck stop: $eased"
"""
                        if static75:
                            prefix='pear75Static'
                            env+="""
reference=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_phase_stop; print(checked_phase_stop(Path.cwd().parent))')
test "${#reference}" = 64
export SIM_PEAR75_STATIC="$reference"
echo "verified 75 mm stationary reference: $reference"
"""
                        if phase75:
                            prefix='pear75Phase'
                            env+="""
phase75=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_ease_stop; print(checked_ease_stop(Path.cwd().parent))')
test "${#phase75}" = 64
export SIM_PEAR75_PHASE="$phase75"
echo "verified 75 mm eased stop: $phase75"
"""
                            if cubic75:
                                prefix='pear75Cubic'
                                env+="""
cubic75=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_sync_stop; print(checked_sync_stop(Path.cwd().parent))')
test "${#cubic75}" = 64
export SIM_PEAR75_CUBIC="$cubic75"
echo "verified 75 mm sync stop: $cubic75"
"""
                                if side75:
                                    prefix='pear75Side'
                                    env+="""
side75=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_cubic_stop; print(checked_cubic_stop(Path.cwd().parent))')
test "${#side75}" = 64
export SIM_PEAR75_SIDE="$side75"
echo "verified 75 mm cubic stop: $side75"
"""
                                    if rise75:
                                        prefix='pear75Rise'
                                        env+="""
rise75=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_side_stop; print(checked_side_stop(Path.cwd().parent))')
test "${#rise75}" = 64
export SIM_PEAR75_RISE="$rise75"
echo "verified 75 mm side stop: $rise75"
"""
                                    if ramp75:
                                        prefix='pear75Ramp'
                                        env+="""
ramp75=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_rise_stop; print(checked_rise_stop(Path.cwd().parent))')
test "${#ramp75}" = 64
export SIM_PEAR75_RAMP="$ramp75"
echo "verified 75 mm rise stop: $ramp75"
"""
                                        if late75:
                                            prefix='pear75Late'
                                            env+="""
test ! -e "$root/audits/recovery_v02/PAUSE"
late75=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_ramp_stop; print(checked_ramp_stop(Path.cwd().parent))')
test "${#late75}" = 64
export SIM_PEAR75_LATE="$late75"
echo "verified 75 mm ramp stop: $late75"
"""
                                            if flex75:
                                                prefix='pear75Flex'
                                                env+="""
test ! -e "$root/audits/recovery_v02/PAUSE"
flex75=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_late_stop; print(checked_late_stop(Path.cwd().parent))')
test "${#flex75}" = 64
export SIM_PEAR75_FLEX="$flex75"
echo "verified 75 mm late stop: $flex75"
"""
                            if sync75:
                                prefix='pear75Sync'
                                env+="""
sync75=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_lag_stop; print(checked_lag_stop(Path.cwd().parent))')
test "${#sync75}" = 64
export SIM_PEAR75_SYNC="$sync75"
echo "verified 75 mm lag stop: $sync75"
"""
                            if lag75:
                                prefix='pear75Lag'
                                env+="""
lag75=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_dwell_stop; print(checked_dwell_stop(Path.cwd().parent))')
test "${#lag75}" = 64
export SIM_PEAR75_LAG="$lag75"
echo "verified 75 mm dwell stop: $lag75"
"""
                            if dwell75:
                                prefix='pear75Dwell'
                                env+="""
dwell75=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_static_stop; print(checked_static_stop(Path.cwd().parent))')
test "${#dwell75}" = 64
export SIM_PEAR75_DWELL="$dwell75"
echo "verified 75 mm static sweep stop: $dwell75"
"""
                            if lead75:
                                prefix='pear75Lead'
                                env+="""
lead75=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear75 import checked_phase_stop; print(checked_phase_stop(Path.cwd().parent))')
test "${#lead75}" = 64
export SIM_PEAR75_LEAD="$lead75"
echo "verified 75 mm phase stop: $lead75"
"""
    elif stationary in ('pear-aperture-band76','pear-aperture-band76-slow','pear-aperture-band76-sweep',
                         'pear-aperture-band76-open','pear-aperture-band76-hold','pear-aperture-band76-lift',
                         'pear-aperture-band76-static','pear-aperture-band76-dwell','pear-aperture-band76-sync',
                         'pear-aperture-band76-ramp','pear-aperture-band76-firm','pear-aperture-band76-center',
                         'pear-aperture-band76-opposite','pear-aperture-band76-seven'):
        if host!='29': raise ValueError('29 only')
        static76=stationary.endswith('-static')
        dwell76=stationary.endswith('-dwell')
        sync76=stationary.endswith('-sync')
        opposite76=stationary.endswith('-opposite')
        center76=opposite76 or stationary.endswith('-center')
        seven76=stationary.endswith('-seven')
        firm76=seven76 or center76 or stationary.endswith('-firm')
        ramp76=firm76 or stationary.endswith('-ramp')
        if static76 or dwell76 or sync76 or ramp76:
            stationary='pear-aperture-band76-lift'
        prefix='pear76Cal'
        flags=f'--can-planner-screen {planner} --long-fixture 0'
        env="""test ! -e "$root/audits/recovery_v02/PAUSE"
test ! -e "$root/audits/recovery_v02/BUILDING"
export CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1 SIM_LONG_BAND_MM=76 SIM_LONG_ENTRY=pearBand76Cal
"$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear_plan import verify_band76,paired76; verify_band76(Path.cwd().parent); paired76(Path.cwd().parent)'
echo "verified 76 mm stationary prerequisites"
"""
        if stationary.endswith('-slow'):
            prefix='pear76Slow'
            env=env.replace('pearBand76Cal','pearBand76Slow')
            env+="""test ! -e "$root/audits/recovery_v02/PAUSE"
"$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear_plan import calibration76; print(calibration76(Path.cwd().parent))'
"""
        elif stationary.endswith(('-sweep','-open','-hold','-lift')):
            prefix='pear76Sweep'
            env=env.replace('pearBand76Cal','pearBand76Sweep')
            env+="""test ! -e "$root/audits/recovery_v02/PAUSE"
digest=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear_plan import slow76; print(slow76(Path.cwd().parent)[1]["sha256"])')
test "${#digest}" = 64
export SIM_LONG_SWEEP76_SHA="$digest"
echo "verified 76 mm slow calibration: $digest"
"""
            if stationary.endswith(('-open','-hold','-lift')):
                prefix='pear76Open'
                env=env.replace('pearBand76Sweep','pearBand76Open')
                env+="""proof=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from audit_pear76_sweep import checked76; print(checked76(Path.cwd().parent)["sha256"])')
test "${#proof}" = 64
test ! -e "$root/audits/recovery_v02/PAUSE"
test ! -e "$root/audits/recovery_v02/BUILDING"
test ! -e "$root/audits/recovery_v02/MIGRATING"
export SIM_LONG_OPEN76_SHA="$proof"
echo "verified 76 mm sweep for forward open only: $proof"
"""
                if stationary.endswith(('-hold','-lift')):
                    prefix='pear76Hold'
                    env=env.replace('pearBand76Open','pearBand76Hold')
                    env+="""receipt=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear76_hold import checked_open; print(checked_open(Path.cwd().parent)["sha256"])')
test "${#receipt}" = 64
test ! -e "$root/audits/recovery_v02/PAUSE"
test ! -e "$root/audits/recovery_v02/MIGRATING"
test ! -e "$root/audits/recovery_v02/BUILDING"
export SIM_LONG_HOLD76_SHA="$receipt"
echo "verified 76 mm approach for stationary encoder hold only: $receipt"
"""
                    if stationary.endswith('-lift'):
                        prefix='pear76Lift'
                        env=env.replace('pearBand76Hold','pearBand76Lift')
                        env+="""held=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear76_hold import checked_hold; print(checked_hold(Path.cwd().parent)["open_sha"])')
test "${#held}" = 64
test ! -e "$root/audits/recovery_v02/PAUSE"
test ! -e "$root/audits/recovery_v02/BUILDING"
test ! -e "$root/audits/recovery_v02/MIGRATING"
export SIM_LONG_LIFT76_SHA="$held"
echo "verified 76 mm bilateral hold for guarded departure only: $held"
"""
                        if static76:
                            prefix='pear76Static'
                            env+="""stop=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear76_hold import checked_stop; print(checked_stop(Path.cwd().parent))')
test "${#stop}" = 64
export SIM_LONG_STATIC76_SHA="$stop"
echo "verified deck stop for stationary control only: $stop"
"""
                        if dwell76:
                            prefix='pear76Dwell'
                            env+="""stop=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear76_hold import checked_static; print(checked_static(Path.cwd().parent))')
test "${#stop}" = 64
test ! -e "$root/audits/recovery_v02/PAUSE"
test ! -e "$root/audits/recovery_v02/BUILDING"
test ! -e "$root/audits/recovery_v02/MIGRATING"
export SIM_LONG_DWELL76_SHA="$stop"
echo "verified stationary preflight rejection for 76 mm dwell and departure: $stop"
"""
                        if sync76:
                            prefix='pear76Sync'
                            env+="""stop=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear76_hold import checked_dwell; print(checked_dwell(Path.cwd().parent))')
test "${#stop}" = 64
test ! -e "$root/audits/recovery_v02/PAUSE"
test ! -e "$root/audits/recovery_v02/BUILDING"
test ! -e "$root/audits/recovery_v02/MIGRATING"
export SIM_LONG_SYNC76_SHA="$stop"
echo "verified 76 mm dwell stop for synchronized departure only: $stop"
"""
                        if ramp76:
                            prefix='pear76Ramp'
                            env+="""stop=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear76_hold import checked_sync; print(checked_sync(Path.cwd().parent))')
test "${#stop}" = 64
test ! -e "$root/audits/recovery_v02/PAUSE"
test ! -e "$root/audits/recovery_v02/BUILDING"
test ! -e "$root/audits/recovery_v02/MIGRATING"
export SIM_LONG_RAMP76_SHA="$stop"
echo "verified 76 mm sync grasp rejection for encoder preload only: $stop"
"""
                            if firm76:
                                prefix='pear76Firm'
                                env+="""firm=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear76_hold import checked_ramp; print(checked_ramp(Path.cwd().parent))')
test "${#firm}" = 64
test ! -e "$root/audits/recovery_v02/PAUSE"
test ! -e "$root/audits/recovery_v02/BUILDING"
test ! -e "$root/audits/recovery_v02/MIGRATING"
export SIM_LONG_FIRM76_SHA="$firm"
echo "verified four-step preload rejection for six-step preload only: $firm"
"""
                                if seven76:
                                    prefix='pear76Seven'
                                    env+="""seven=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear76_hold import checked_opposite; print(checked_opposite(Path.cwd().parent))')
test "${#seven}" = 64
test ! -e "$root/audits/recovery_v02/PAUSE"
test ! -e "$root/audits/recovery_v02/BUILDING"
test ! -e "$root/audits/recovery_v02/MIGRATING"
export SIM_LONG_SEVEN76_SHA="$seven"
echo "verified both lateral rejections for seven-axis timing only: $seven"
"""
                                if center76:
                                    prefix='pear76Center'
                                    env+="""center=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear76_hold import checked_firm; print(checked_firm(Path.cwd().parent))')
test "${#center}" = 64
test ! -e "$root/audits/recovery_v02/PAUSE"
test ! -e "$root/audits/recovery_v02/BUILDING"
test ! -e "$root/audits/recovery_v02/MIGRATING"
export SIM_LONG_CENTER76_SHA="$center"
echo "verified six-step preload rejection for centered departure only: $center"
"""
                                    if opposite76:
                                        prefix='pear76Opposite'
                                        env+="""opposite=$("$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear76_hold import checked_center; print(checked_center(Path.cwd().parent))')
test "${#opposite}" = 64
test ! -e "$root/audits/recovery_v02/PAUSE"
test ! -e "$root/audits/recovery_v02/BUILDING"
test ! -e "$root/audits/recovery_v02/MIGRATING"
export SIM_LONG_OPPOSITE76_SHA="$opposite"
echo "verified center rejection for opposite departure only: $opposite"
"""
    elif stationary in ('pear-plan-76-0','pear-plan-76-1'):
        if host!='29': raise ValueError('29 only')
        prefix='pear76Plan'+stationary[-1]
        flags=f'--can-planner-screen {planner} --long-fixture {stationary[-1]}'
        env="""test ! -e "$root/audits/recovery_v02/PAUSE"
export CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1 SIM_LONG_BAND_MM=76 SIM_LONG_ENTRY=pearBand76
"$root/sim_runtime_v01/venv/bin/python" -B -c 'from pathlib import Path; from pear_plan import verify_band76; verify_band76(Path.cwd().parent)'
echo "verified 76 mm paired screens"
"""
    elif stationary in ('pear-plan-band0','pear-plan-band1'):
        if host!='29': raise ValueError('29 only')
        prefix='pearBandPlan'+stationary[-1]
        flags=f'--can-planner-screen {planner} --long-fixture {stationary[-1]}'
        env='export CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1 SIM_LONG_BAND_MM=75 SIM_LONG_ENTRY=pearBand75'
    elif stationary in ('pear-plan0','pear-plan1','pear-plan-deep0','pear-plan-deep1'):
        if host!='29': raise ValueError('29 only')
        cases='PearCiderBottle'
        prefix='pearPlan'+stationary[-1]
        flags=f'--can-planner-screen {planner} --long-fixture {stationary[-1]}'
        env='export CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1 SIM_LONG_BAND_MM=60 SIM_LONG_ENTRY=pear2475'
        if stationary.startswith('pear-plan-deep'):
            prefix='pearDeepPlan'+stationary[-1]
            env=env.replace('pear2475','pear2300')
    elif stationary in ('pear-aperture-deep','pear-aperture-deep-open','pear-aperture-deep-slow','pear-aperture-deep-slow-sweep','pear-aperture-deep-slow-open','pear-aperture-deep-slow-close','pear-aperture-deep-slow-lift','pear-aperture-eased-lift','pear-aperture-hold-test','pear-aperture-preload','pear-aperture-linear','pear-aperture-firm','pear-aperture-fine','pear-aperture-tangent','pear-aperture-tangent-rise','pear-aperture-counter-rise','pear-aperture-shoulder-lead','pear-aperture-wrist-lag','pear-aperture-flex-ease') or (stationary and stationary.startswith('pear-aperture-deep-sweep:')):
        if host!='29': raise ValueError('29 only')
        static_test=stationary=='pear-aperture-hold-test'
        linear=stationary=='pear-aperture-linear'
        shoulder_lead=stationary=='pear-aperture-shoulder-lead'
        flex_ease=stationary=='pear-aperture-flex-ease'
        wrist_lag=flex_ease or stationary=='pear-aperture-wrist-lag'
        fine=shoulder_lead or wrist_lag or stationary=='pear-aperture-fine'
        counter_rise=stationary=='pear-aperture-counter-rise'
        taller=counter_rise or stationary=='pear-aperture-tangent-rise'
        tangent=taller or stationary=='pear-aperture-tangent'
        firm=fine or tangent or stationary=='pear-aperture-firm'
        preload=linear or firm or stationary=='pear-aperture-preload'
        eased=static_test or preload or stationary=='pear-aperture-eased-lift'
        if eased:
            stationary='pear-aperture-deep-slow-lift'
        cases='PearCiderBottle'
        prefix='pearDepthCal' if stationary=='pear-aperture-deep' else 'pearDepthSweep'
        flags=f'--can-planner-screen {planner} --long-fixture 0'
        env='export CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1 SIM_LONG_BAND_MM=60 SIM_LONG_ENTRY=pear2300 SIM_PEAR_APERTURE=1'
        if stationary in ('pear-aperture-deep-slow-sweep','pear-aperture-deep-slow-open','pear-aperture-deep-slow-close','pear-aperture-deep-slow-lift'):
            prefix='pearSlowSweep'
            env+=' SIM_PEAR_SLOW_SWEEP=9f701e84de744f5af8d4248820e2b1e28b32ba91039e4feb385a57258b18e857'
        if stationary in ('pear-aperture-deep-slow-open','pear-aperture-deep-slow-close','pear-aperture-deep-slow-lift'):
            prefix='pearSlowOpen'
            env+=' SIM_PEAR_SLOW_OPEN=adf71c957b4725032f759d6a7ef9a6fcae31ee99a90ab4b3f95c495eebcb10da'
        if stationary in ('pear-aperture-deep-slow-close','pear-aperture-deep-slow-lift'):
            prefix='pearSlowClose'
            env+=' SIM_PEAR_CLOSE=9af5d57412b0b1f4d2b7f4b8e6e9f41e770461b7f5d95e09b600af2311b21ffb'
            if stationary=='pear-aperture-deep-slow-lift':
                prefix='pearSlowLift'
                env+=' SIM_PEAR_LIFT=98f9a87c1e550bfa019502ef508590178759cd3fc5ddb00f24dddb52ff951623'
                if eased:
                    prefix='pearEasedLift'
                    env+=' SIM_PEAR_EASE=f6194375a1c7feee1696a15cf0db1221afa099a8f4778c340cb2c81b901d9a3f'
                    if static_test:
                        prefix='pearStaticTest'
                        env+=' SIM_PEAR_STATIC=1'
                    if preload:
                        prefix='pearPreload'
                        env+=' SIM_PEAR_PRELOAD=1'
                        if firm:
                            prefix='pearFirm'
                            env+=' SIM_PEAR_FIRM=1'
                            if fine:
                                prefix='pearFine'
                                env+=' SIM_PEAR_FINE=1'
                                if shoulder_lead:
                                    prefix='pearShoulderLead'
                                    env+=' SIM_PEAR_SHOULDER_LEAD=1'
                                if wrist_lag:
                                    prefix='pearWristLag'
                                    env+=' SIM_PEAR_WRIST_LAG=1'
                                    if flex_ease:
                                        prefix='pearFlexEase'
                                        env+=' SIM_PEAR_FLEX_EASE=1'
                            if tangent:
                                prefix='pearTangent'
                                env+=' SIM_PEAR_TANGENT=1'
                                if taller:
                                    prefix='pearTangentRise'
                                    env+=' SIM_PEAR_TANGENT_RISE=1'
                                    if counter_rise:
                                        prefix='pearCounterRise'
                                        env+=' SIM_PEAR_COUNTER_RISE=1'
                        if linear:
                            prefix='pearLinear'
                            env+=' SIM_PEAR_LINEAR=1'
        if stationary=='pear-aperture-deep-slow':
            prefix='pearDepthSlow'
            env+=' SIM_PEAR_SLOW=1'
        if stationary=='pear-aperture-deep-open':
            prefix='pearDepthOpen'
            env+=' SIM_PEAR_OPEN=1 SIM_STATIONARY_SWEEP=3a8c92536380cd0fa047e8fb39d5f2adfc26eb05ce8f58d22d59b87357a5baad'
    elif stationary=='pear-aperture' or (stationary and stationary.startswith('pear-sweep:')):
        if host!='29': raise ValueError('29 only')
        cases='PearCiderBottle'
        prefix='pearStationary'
        flags=f'--can-planner-screen {planner} --long-fixture 0'
        env='export CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1 SIM_LONG_BAND_MM=60 SIM_LONG_ENTRY=split565 SIM_PEAR_APERTURE=1'
        if stationary.startswith('pear-sweep:'):
            prefix='pearSweep'
    elif stationary and stationary.startswith(('tonic-calibrate:','tonic-center-sweep:','tonic-center-open:','tonic-reverse:')):
        digest=stationary.split(':',1)[1]
        reverse=stationary.startswith('tonic-reverse:')
        opening=reverse or stationary.startswith('tonic-center-open:')
        if opening and (len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError('expected centered sweep digest')
        if opening or stationary.startswith('tonic-center-sweep:'):
            digest='f202a6816154c44dbc9ce858b1cff56dac8273e63ca70f597d9dd44cea1380c4'
        if host!='29' or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('expected reviewed center planner on 29')
        cases='TonicWaterCan'
        prefix='tonicCenterSweep' if stationary.startswith('tonic-center-sweep:') else 'tonicCenterCal'
        flags=f'--tonic-aperture {planner}'
        env='export CONTACT_PAD_AUDIT=1 CONTACT_POSTHOC_GEOMETRY=1'
        env+=' SIM_TONIC_CENTER=d171a6038663c8dd33dc847fb13194b927e97b95200b4b6e28bcb83a2a879485'
        env+=f' SIM_TONIC_CENTER_PLAN={digest}'
        if opening:
            prefix='tonicCenterOpen'
            env+=' SIM_STATIONARY_SWEEP=81765b963e1a12f43c92bd3f2842923360f523147592853fe4992260e8b5fa4a'
            if reverse:
                prefix='tonicReverse'
                env+=' SIM_CENTER_OPEN=817a83a71db3aa416b8af736974da7f7bf30026b73755b9c811427db51ebc00c'
                env+=' SIM_TONIC_REVERSE='+stationary.split(':',1)[1]
            else:
                env+=' SIM_CENTER_OPEN='+stationary.split(':',1)[1]
    elif stationary and stationary.startswith('tonic-center:'):
        digest=stationary.split(':',1)[1]
        if host!='29' or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('expected reviewed tonic screen on 29')
        cases='TonicWaterCan'
        prefix='tonicCenterPlan'
        flags=f'--can-planner-screen {planner}'
        env=f'export CONTACT_POSTHOC_GEOMETRY=1 SIM_TONIC_CENTER={digest}'
    elif stationary=='can-planner':
        if host!='29': raise ValueError('29 only')
        cases='TonicWaterCan'
        prefix='canPlanner'
        flags=f'--can-planner-screen {planner}'
        env=''
    elif stationary in ('multi-pose','can-poses','more-cans','couple','can-couple','counter','delayed','outpulse','trimpulse'):
        from multi_pose_survey import CASES,CAN_CASES,MORE_CANS,COUPLE_CASES,CAN_COUPLE
        if host!='29': raise ValueError('29 only')
        prefix,group={'multi-pose':('multiPose',CASES),'can-poses':('canPoses',CAN_CASES),
                      'can-couple':('canCouple',CAN_COUPLE),
                      'counter':('counterFall',COUPLE_CASES),
                      'delayed':('delayFall',COUPLE_CASES),
                      'outpulse':('outPulse',COUPLE_CASES),
                      'trimpulse':('trimPulse',COUPLE_CASES),
                      'couple':('coupleFall',COUPLE_CASES),'more-cans':('moreCans',MORE_CANS)}[stationary]
        cases=' '.join(group)
        flags='--'+stationary if stationary in ('counter','delayed','outpulse','trimpulse') else ''
        env='export CONTACT_POSTHOC_GEOMETRY=1'
    elif stationary in ('wheat-entry','wheat-close','wheat-lift'):
        if host!='96': raise ValueError('96 only')
        cases='WheatBeerCan'
        prefix='finePadEntryWheat'
        flags=f'--rest-entry {planner} "$root/{parent}/boundedSweepWheatBeerCan96.uCV0mSdQ/vision/WheatBeerCan_tip/dry_grasp.json"'
        env='export SIM_SHAPE_WRIST=1 CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1 SIM_LANDING_DETAIL=1 SIM_WHEAT_DETAIL=1'
        if stationary=='wheat-lift':
            env+=' SIM_WHEAT_LIFT=1'
        if stationary in ('wheat-close','wheat-lift'):
            prefix='encoderCloseWheat'
            if stationary=='wheat-lift': prefix='wheatLift'
            flags+=f' --rest-close "$root/{parent}/finePadEntryWheat96.oiRudwFs/vision/full_shelf_visual_readback.json"'
    elif stationary=='wheat-aperture':
        if host!='96': raise ValueError('96 only')
        cases='WheatBeerCan'
        prefix='jawCalibration'
        flags=f'--wheat-aperture {planner} "$root/{parent}/denseSweepWheatBeerCan96.UiqWwW20/vision/WheatBeerCan_tip"'
        env='export CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1'
    elif stationary:
        if (host,stationary) not in EMPTY_SOURCES and (host,stationary)!=('96','AppleJuicePET'):
            raise ValueError('unknown shoulder case')
        cases=stationary
        prefix='singleGeometry'+stationary
        flags=f'--screen-planner {planner} --arm-geometry'
        env='export CONTACT_POSTHOC_GEOMETRY=1 CONTACT_PAD_AUDIT=1 SIM_SUPPORT_INVENTORY=1'
        if stationary=='BerryEnergyCan':
            env+=' SIM_ARM_RING=1'
    if stationary and stationary.startswith(('pear-plan','pear-aperture','pear-sweep:','sake-mid:','sake-depth:','sake-transition:')):
        from multi_pose_survey import COUPLE_CASES
        cases=' '.join(COUPLE_CASES)
        prefix+='Group'
    if stationary and stationary.startswith(('pear-sweep:','pear-aperture-deep-sweep:','tonic-center-sweep:')):
        digest=stationary.split(':',1)[1]
        if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('expected stationary readback digest')
        env+=f' SIM_STATIONARY_SWEEP={digest}'
    body=f'''set -eu
root={root}
cd "$root/{parent}"
run=$(mktemp -d "$PWD/{prefix}{host}.XXXXXXXX")
cd "$run"
tar xzf -
sha256sum --quiet -c source.sha256
exec 9>>"$root/{parent}/{lock}"
flock {'-w 7200' if follow or donor or turns or entry or empty or stationary else '-n'} 9 || exit 23
gpu=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
test -z "$gpu" || exit 24
test $(df -Pk . | tail -1 | awk '{{print $4}}') -gt 8388608
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json MS_ASSET_DIR="$root/sim_runtime_v01/ms_assets" XDG_CACHE_HOME="$run/cache"
export CONTACT_PROFILE=1 CONTACT_SECTIONS=1 CONTACT_ASSETS="$root/shelf_recovery_assets_v01/RoboBenchMart/assets/preprocessed"
export CONTACT_SURFACE=1 CONTACT_RECOVERY=1 CONTACT_REFINE=1 CONTACT_CENTER=heel CONTACT_LANE_FIT=1 CONTACT_TIP_AUDIT=1
export SIM_BOTTLE_REGISTRATION_SCREEN={int(register)}
export SIM_SHORT_CAN_SCREEN={int(bool(resume96 or donor))} SIM_REST_DONOR_FIRST={int(bool(donor))}
{env}
nohup "$root/sim_runtime_v01/venv/bin/python" -Bu stock_contact_audit.py {host} "$root" "$root/{station}/work/aligned_stations.json" --cases {cases} {flags} </dev/null >batch.log 2>&1 &
echo "$run $!"
'''
    if stationary in ('multi-pose','can-poses','more-cans','couple','can-couple','counter','delayed','outpulse','trimpulse'):
        body=body.replace(' stock_contact_audit.py ', ' multi_pose_survey.py ')
    if stationary=='coffee-planner':
        body=body.replace(' stock_contact_audit.py ', ' coffee_batch.py ')
    if stationary=='berry-planner':
        body=body.replace(' stock_contact_audit.py ', ' berry_batch.py ')
    if stationary in ('long-planner','long-sixty','long-tilt','long-half','long-split'):
        body=body.replace(' stock_contact_audit.py ', ' long_planner_batch.py ')
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as tar:
        hashes=[]
        for p in sorted([*HERE.glob('*.py'),HERE/'recovery_profiles.json']):
            if p.name.startswith('test_'): continue
            data=p.read_bytes()
            hashes.append(hashlib.sha256(data).hexdigest()+'  '+p.name)
            info=tarfile.TarInfo(p.name); info.size=len(data)
            tar.addfile(info,io.BytesIO(data))
        data=('\n'.join(hashes)+'\n').encode()
        info=tarfile.TarInfo('source.sha256'); info.size=len(data)
        tar.addfile(info,io.BytesIO(data))
    if donor or turns or entry or empty or stationary:
        import shlex
        if turns:
            selection='''previous="$root/audits/recovery_v02/shoulderBands29.6tnAh50u"
grep -qx 'observed 7 errors 0' "$previous/batch.log"
(cd "$previous" && sha256sum --quiet -c source.sha256)
cases=$(python3 -B -c 'import sys,pathlib,shape_batch_sim as s;print(*s.turn_cases(pathlib.Path(sys.argv[1])))' "$previous/vision")
test -n "$cases"
echo "turn cases: $cases"
'''
            if audit_turns:
                selection='''previous="$root/audits/recovery_v02/registeredTurns29.mNRkPAFk"
grep -qx 'observed 4 errors 0' "$previous/batch.log"
(cd "$previous" && sha256sum --quiet -c source.sha256)
cases=$(python3 -B -c 'import sys,json,shape_batch_sim as s;print(*s.audit_cases(json.load(open(sys.argv[1]))))' "$previous/vision/full_shelf_visual_readback.json")
test -n "$cases"
echo "audit cases: $cases"
'''
            body=body.replace('nohup ',selection+'nohup ')
        init,work=body.split('exec 9>>')
        work='set -eu\nexec 9>>'+work.replace('nohup ','exec ').split(' 2>&1 &')[0]+' 2>&1'
        body=init+'export root run\nnohup bash -c '+shlex.quote(work)+' </dev/null >queue.log 2>&1 &\necho "$run $!"\n'
    if follow:
        import shlex
        init,work=body.split('exec 9>>')
        select=f'''previous="$root/{parent}/shapeTransfer96.gvNv6uHr"
grep -qx 'observed 18 errors 0' "$previous/batch.log"
(cd "$previous" && sha256sum --quiet -c source.sha256)
export SIM_SHORT_CAN_SCREEN=1
cases=$(python3 -B -c 'import sys,json,shape_batch_sim as s; print(*s.short_cases(json.load(open(sys.argv[1])),sys.argv[2:]))' "$previous/vision/full_shelf_visual_readback.json" {cases})
test -n "$cases"
echo "short cases: $cases"
'''
        work='set -eu\nexec 9>>'+work.replace('nohup ',select+'exec ').replace('--cases '+cases,'--cases $cases').split(' 2>&1 &')[0]+' 2>&1'
        body=init+'export root run\nnohup bash -c '+shlex.quote(work)+' </dev/null >queue.log 2>&1 &\necho "$run $!"\n'
    subprocess.run(['ssh','-T','-o','BatchMode=yes',target,body],input=buf.getvalue(),check=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('host',choices=HOSTS)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--short',action='store_true')
    mode.add_argument('--register',action='store_true')
    mode.add_argument('--resume96',action='store_true')
    mode.add_argument('--split',action='store_true')
    mode.add_argument('--donor',action='store_true')
    mode.add_argument('--inset',dest='donor',action='store_const',const='inset')
    mode.add_argument('--pad-depth',dest='donor')
    mode.add_argument('--fan',dest='donor',type=lambda sku:(sku,))
    mode.add_argument('--visible-ends',dest='donor',type=lambda sku:(sku,'ends'))
    mode.add_argument('--aisle-ends',dest='donor',type=lambda sku:(sku,'ends','aisle'))
    mode.add_argument('--jaw-probe',dest='donor',type=lambda sku:(sku,'ends','aisle','jaw'))
    mode.add_argument('--axial-probe',dest='donor',choices=[(sku,'ends','aisle','axial')
                      for sku in ('CherrySodaCan','GrapeSodaCan')],type=lambda sku:(sku,'ends','aisle','axial'))
    mode.add_argument('--turns',action='store_true')
    mode.add_argument('--audit-turns',action='store_true')
    mode.add_argument('--entry')
    mode.add_argument('--close')
    mode.add_argument('--lift')
    mode.add_argument('--compensate')
    mode.add_argument('--full-lift')
    mode.add_argument('--carry')
    mode.add_argument('--turn-trim')
    mode.add_argument('--hover')
    mode.add_argument('--sake-seat',action='store_true')
    mode.add_argument('--pear-seat',dest='sake_seat',action='store_const',const='pear')
    mode.add_argument('--pear-ring-preview',dest='sake_seat',action='store_const',const='pear_ring')
    mode.add_argument('--pear-ring-seat',dest='sake_seat',action='store_const',const='pear_ring_seat')
    mode.add_argument('--sake-ring-preview',dest='sake_seat',action='store_const',const='ring_preview')
    mode.add_argument('--sake-ring-seat',dest='sake_seat',action='store_const',const='ring_seat')
    mode.add_argument('--amber-level',dest='sake_seat',action='store_const',const='amber_level')
    mode.add_argument('--amber-seat-preview',dest='sake_seat',action='store_const',const='amber_preview')
    mode.add_argument('--amber-seat',dest='sake_seat',action='store_const',const='amber_seat')
    mode.add_argument('--stereo-hover',choices=('MineralWater',))
    mode.add_argument('--level-water',action="store_true")
    mode.add_argument('--seat-water',dest="level_water",action="store_const",const="seat")
    mode.add_argument('--continuous-touch',choices=['MilkCoffeeCan','GrapefruitSodaCan'])
    mode.add_argument('--empty',choices=[sku for _,sku in EMPTY_SOURCES])
    mode.add_argument('--touch',choices=[sku for _,sku in EMPTY_REPLAYS])
    mode.add_argument('--stationary')
    from support_tip_screen import BRUSH_PROFILES
    mode.add_argument('--pad-preview',choices=['lit','lit-aisle','lit-curve','lit-stop','lit-gap',*BRUSH_PROFILES,
                                               'GrapefruitSodaCan-late',*(k+'-pivot' for k in BRUSH_PROFILES),
                                               *(k+'-slide' for k in BRUSH_PROFILES)])
    args=parser.parse_args()
    start(**{('follow' if k=='short' else k):v for k,v in vars(args).items()})
