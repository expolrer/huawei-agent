"""Isolated 75 mm pear calibration, swept-volume checks and open approach."""
import hashlib
import json
import os
from audit_multi_pose import checked, sources
from audit_long_group import review_group


PROOFS = {
    'pearBandPlan0Group29.MqwIqMnq': '1732bda6672b5057f97ea234e8907a9545ede3ada9bd8670dc8e25d6b76de927',
    'pearBandPlan1Group29.fBhiHoRS': '026c5ef470532aac05beb6734bae88a5a653f28d896379430c531d7ba93ca4b1',
}


def reference(parent):
    for i,(name,digest) in enumerate(PROOFS.items()):
        row = review_group(parent,name)
        if row['index']!=i or row['sha256']!=digest or any(row['routes'][s][0]!='screen_only' for s in (1,-1)):
            raise ValueError('unverified 75 mm paired routes')
        if i==0:
            doc = json.loads(checked(parent/name/'vision/full_shelf_visual_readback.json',digest))
            trial, = [r for r in doc['trials'] if r['case']=='PearCiderBottle']
            selected = row,trial['active_view']
    return selected


def stationary(parent):
    from audit_stationary_pair import BAND75, review
    summary = review(parent,'PearCiderBottle',band75=True)
    digest = '76d7dbdd75f1688c57534b620d9010e663758419140b621231f560c6d547d0e2'
    if summary['sha256']!=digest:
        raise ValueError('changed 75 mm calibration')
    doc = json.loads(checked(parent/BAND75[0]/'vision/full_shelf_visual_readback.json',digest))
    trial, = [r for r in doc['trials'] if r['case']=='PearCiderBottle']
    return trial['active_view'],summary


def slow_evidence(parent):
    from audit_berry_slow import evaluate, sweep_verdict
    from audit_stationary_pair import BAND75
    from audit_pear_open import review
    old,summary = stationary(parent)
    job = parent/'pear75SlowGroup29.tP2n77OI'
    sources(job,'df3ae7bccc34e0a30e2252c127dafb34f5257039e55786009986fab0d1f7c2c9')
    assert __debug__ and (job/'batch.log').read_text().splitlines()[-1:] == ['observed 3 errors 0']
    prior = parent/BAND75[0]/'vision'
    raw = (job/'vision/full_shelf_visual_readback.json').read_bytes()
    doc = json.loads(raw)
    ref = json.loads(checked(prior/'full_shelf_visual_readback.json',summary['sha256']))
    assert doc['loaded_product_actors']==108 and doc['row_gap3']['counts']==[36]*3
    assert doc['aligned_stations_sha256']==ref['aligned_stations_sha256']
    for t,r in zip(doc['trials'],ref['trials'],strict=True):
        assert 'error' not in t and t['disturbance_source']=='external_impulse'
        for k in ('case','station','slot','hold','imposed_disturbance','shelf_from_world',
                  'fixture_audit_only','nominal_box_shelf_m','search_box_shelf_m'):
            assert t[k]==r[k]
        folder = job/'vision'/(t['case']+'_tip')
        frames = [p for p in (prior/folder.name).glob('*.npz') if p.name!='pad_audit.npz']
        assert len(frames)==12 and all((folder/p.name).read_bytes()==p.read_bytes() for p in frames)
        view = t['active_view']
        assert not view['arm_commands'] and not view.get('task_success') and not view.get('closure_commands')
        c = json.loads((folder/'recovery_contacts.json').read_bytes())
        if t['case']!='PearCiderBottle':
            assert c==json.loads((prior/folder.name/'recovery_contacts.json').read_bytes())
            continue
        packet = json.loads((folder/'calibration.json').read_bytes())
        assert all(view[k]==v for k,v in packet.items()) and view['contact_verdict']==sweep_verdict(c)
        assert packet['calibration75']==summary['sha256'] and packet['previous_stop']==review(parent)['sha256']
        assert packet['previous_sweep']=='4b78a7ce1187114a302229ff066b489840133a7df14745f1b9dea672dc340ea2'
        assert all(packet[k]==old[k] for k in ('entry_deg','tilt_deg','setback_m','band_m','additional_grid_um'))
        result = evaluate(packet,c,old,pear=True)
    return packet,dict(result,sha256=hashlib.sha256(raw).hexdigest())


def slow_packet(parent):
    packet,summary = slow_evidence(parent)
    if (summary['sha256']!='c5dca520fe9371dce1483f4b9b0ed34666ab928b5090f761d566506b831fbff9'
            or summary['steps']!=88 or summary['first_violation'] is not None):
        raise ValueError('unverified 75 mm slow readback')
    return packet,summary


def review_sweep(parent):
    from audit_center_sweep import check_paths
    from audit_long_group import verify_group
    job = parent/'pear75SweepGroup29.DQGYmf4i'
    sources(job,'4acff624bf2115100905987274b5036706ee7a22c5bffe4e007689af46a9ad1f')
    if not __debug__ or (job/'batch.log').read_text().splitlines()[-1:]!=['observed 3 errors 0']:
        raise ValueError('incomplete 75 mm sweep')
    calibration,summary = slow_packet(parent)
    vision = job/'vision'
    raw = (vision/'full_shelf_visual_readback.json').read_bytes()
    active = verify_group(parent,vision,json.loads(raw),0,'PearCiderBottle',pear_sweep=True)['active_view']
    packet = json.loads((vision/'PearCiderBottle_tip/sweep.json').read_bytes())
    if (any(active[k]!=v for k,v in packet.items()) or active['task_success']
            or any(packet[k]!=calibration[k] for k in ('entry_deg','tilt_deg','band_m','setback_m','additional_grid_um'))):
        raise ValueError('changed 75 mm sweep')
    return dict(clear=check_paths(packet,calibration,summary,slow=True),sweeps=packet['sweeps'],
                sha256=hashlib.sha256(raw).hexdigest(),motion_authorized=False)


def checked_sweep(parent):
    proof = review_sweep(parent)
    if proof['clear']!=[1,-1] or [r['steps'] for r in proof['sweeps']]!=[1017,1036]:
        raise ValueError('75 mm paired sweep not clear')
    return proof


def checked_open(parent):
    from audit_pear_open import review
    proof = review(parent, slow=True, band75=True)
    if (not __debug__ or proof['status']!='open_approach_only' or proof['steps']!=1025
            or proof['reason'] or proof['motion_authorized']):
        raise ValueError('75 mm forward approach did not finish cleanly')
    return proof


def close_only(guard, checker, pose, width, arm, report, root, out, digest):
    from recovery import Rejected
    from tonic_close import encoder_hold
    parent = root/'audits/recovery_v02'
    proof = checked_open(parent)
    folder = parent/'pear75OpenGroup29.Hp3hgDG1/vision/PearCiderBottle_tip'
    ref = json.loads((folder/'open.json').read_bytes())
    if (not digest or proof['sha256']!=digest or out.name!='PearCiderBottle_tip'
            or not abs(width-.034)<1e-8 or guard.env.sim_freq!=100
            or not abs(float(guard.env.control_timestep)-.05)<1e-7
            or len(guard.tonic_ticks)!=5125 or any(guard.tonic_ticks)
            or not 0<=guard.peak_neighbor_m<=.0015
            or json.loads(json.dumps(dict(report,neighbor_peak_m=guard.peak_neighbor_m),
                                     allow_nan=False))!=ref):
        raise Rejected('unmatched 75 mm approach')
    # Match only measured camera frames. No archived object poses enter the controller.
    frames = sorted(p for p in folder.glob('*.npz') if p.name!='pad_audit.npz')
    if len(frames)!=15 or any((out/p.name).read_bytes()!=p.read_bytes() for p in frames):
        raise Rejected('75 mm camera replay mismatch')
    return encoder_hold(guard, checker, pose, width, arm, report, out, proof, 5125, pear=True)


def checked_hold(parent):
    from audit_pear_closure import review
    proof = review(parent,reverse=False,band75=True)
    receipt = parent/'pear75Verify29.0a760d2330e9/audit.log'
    if (not __debug__ or proof!=json.loads(receipt.read_bytes()) or proof['recovery_passed']
            or proof['open_sha']!='6d3cc0bc07818ed7de144985c90e5225a66ebff1895f10e8406a2b05af1343be'
            or proof['batch_sha']!='27446f66ac70d0e0603843b9534e0ddc7c4f60d075a0cee389d61efc4e0b5104'
            or proof['substeps']!=5430 or proof['closure_commands']!=61):
        raise ValueError('unverified 75 mm hold')
    old = parent/'pear75HoldGroup29.0Ocs0VwU/vision/PearCiderBottle_tip'
    checked(old/'closed.npz','2c0ffb195de61d98ed73e769f6e94a73c681b3c66d20ea6de35cf52540b2ea16')
    checked(old/'hold75_trace.npz','fadea7e1b6e32a54ddeeb173a492676ef91190dbfcad74e4febb92ceba2ffd5c')
    return proof


def lift_only(guard,checker,pose,arm,report,root,out,fixed,wrist,initial,actual,digest,*,recheck=None):
    import numpy as np
    from recovery import Rejected
    from tonic_lift import guarded_departure
    parent = root/'audits/recovery_v02'
    proof = checked_hold(parent)
    folder = parent/'pear75HoldGroup29.0Ocs0VwU/vision/PearCiderBottle_tip'
    offset = proof['substeps']
    if (proof['open_sha']!=digest or out.name!=folder.name or guard.phase!='close'
            or report['status']!='encoder_hold_only' or report['motion_authorized']
            or report['side']!=1 or report['band_m']!=.075
            or len(guard.tonic_ticks)!=offset or guard.tonic_ticks[-40:]!=[2]*40
            or not guard.held() or guard.water_load_cap!=50
            or json.loads(json.dumps(dict(report,neighbor_peak_m=guard.peak_neighbor_m),
                                     allow_nan=False))!=json.loads(checked(folder/'open.json',digest))
            or (out/'closed.npz').read_bytes()!=(folder/'closed.npz').read_bytes()):
        raise Rejected('75 mm hold replay mismatch')
    # Match the full live prefix, then continue from the live encoder command only.
    with np.load(folder/'hold75_trace.npz',allow_pickle=False) as z:
        if (not np.array_equal(initial,z['initial_q']) or not np.array_equal(actual,z['actual'])
                or not np.array_equal(guard.hold75_commands,z['requested_arm7_drive'])):
            raise Rejected('75 mm hold substep mismatch')
    report['status']='departure_stopped'
    trial=report['departure']=dict(status='planning',fixed=fixed,wrist=wrist,steps=[],hold75_sha=digest)
    if (fixed['status']!='visible_target_pose_confirmed'
            or wrist['status']!='wrist_pose_confirmed_against_offsets'):
        raise Rejected('75 mm hold visual ambiguity')
    grip=(report['encoder_trace'][-1][0]-.02)/.03
    ease = 'SIM_PEAR75_EASE' in os.environ
    if ease:
        trial.update(ease75_sha=os.environ['SIM_PEAR75_EASE'],segment_steps=24)
    if 'SIM_PEAR75_PHASE' in os.environ:
        trial['phase75_sha']=os.environ['SIM_PEAR75_PHASE']
    if 'SIM_PEAR75_LEAD' in os.environ:
        trial['lead75_sha']=os.environ['SIM_PEAR75_LEAD']
    if 'SIM_PEAR75_STATIC' in os.environ:
        trial.update(static_control=True,static75_sha=os.environ['SIM_PEAR75_STATIC'])
    if 'SIM_PEAR75_DWELL' in os.environ:
        trial['dwell75_sha']=os.environ['SIM_PEAR75_DWELL']
    if 'SIM_PEAR75_LAG' in os.environ:
        trial['lag75_sha']=os.environ['SIM_PEAR75_LAG']
    if 'SIM_PEAR75_SYNC' in os.environ:
        trial['sync75_sha']=os.environ['SIM_PEAR75_SYNC']
    if 'SIM_PEAR75_CUBIC' in os.environ:
        trial['cubic75_sha']=os.environ['SIM_PEAR75_CUBIC']
    if 'SIM_PEAR75_SIDE' in os.environ:
        trial['side75_sha']=os.environ['SIM_PEAR75_SIDE']
    if 'SIM_PEAR75_RISE' in os.environ:
        trial['rise75_sha']=os.environ['SIM_PEAR75_RISE']
    if 'SIM_PEAR75_RAMP' in os.environ:
        trial.update(ramp75_sha=os.environ['SIM_PEAR75_RAMP'],floor_m=report['floor_m'])
    if 'SIM_PEAR75_LATE' in os.environ:
        trial['late75_sha']=os.environ['SIM_PEAR75_LATE']
    if 'SIM_PEAR75_FLEX' in os.environ:
        trial['flex75_sha']=os.environ['SIM_PEAR75_FLEX']
    guarded_departure(guard,checker,pose,arm,grip,out,trial,offset,ease=ease,recheck=recheck)
    report['status']=trial['status']


def checked_departure_stop(parent):
    from audit_pear75_departure import review
    if not __debug__:
        raise ValueError('departure audit requires assertions')
    checked(parent/'pear75LiftGroup29.wGUMkqCN/vision/PearCiderBottle_tip/open.json',
            '61cb54bb718a83885dd887ce45bb094c4eed9d7bc681ee4432b6e61ba84fa7f3')
    v = review(parent)
    u = v['departure']
    if (v['sha256']!='b14ba9505e7373e1104b5ac76eddd3b6ae2c7a6deba3004a660d672d9d9854fa'
            or v['status']!='departure_stopped' or v['neighbor_mm']!=0 or v['surface']['hits']
            or v['reason']!='new or increasing deck contact during held motion'
            or u['ticks']!=4 or u['requested']!=30 or u['first']!={'deck':4}):
        raise ValueError('unexpected prior 75 mm departure stop')
    return v['sha256']


def checked_ease_stop(parent):
    from audit_pear75_departure import review
    if not __debug__:
        raise ValueError('eased audit requires assertions')
    checked(parent/'pear75EaseGroup29.3SmQdZ80/vision/PearCiderBottle_tip/open.json',
            'e7ff8baae096737c389412c4d88ea3bc5140831572f1d65f4a76059e7a90fc93')
    v=review(parent,eased=True)
    u=v['departure']
    if (v['sha256']!='3fa033735facd5e84d44e75cdf6bfe9cd00dca723cbe9e12824647004ee59957'
            or v['status']!='departure_stopped' or v['neighbor_mm']!=0 or v['surface']['hits']
            or v['reason']!='new or increasing deck contact during held motion'
            or u['ticks']!=24 or u['requested']!=84 or u['first']!={'deck':24}):
        raise ValueError('unexpected 75 mm eased departure')
    return v['sha256']


def checked_phase_stop(parent):
    from audit_pear75_departure import review
    if not __debug__:
        raise ValueError('phase audit requires assertions')
    checked(parent/'pear75PhaseGroup29.UD2eZB79/vision/PearCiderBottle_tip/open.json',
            '1195e82ebd096c75050646877089e4348bbc9eb3aa628f73c19ae7d666a80721')
    v=review(parent,eased=True,phased=True)
    u=v['departure']
    if (v['sha256']!='eb78cd2e02285bfaf12cfe149944888cae96981056ed36f4609a6575bdcb0735'
            or v['status']!='departure_stopped' or v['neighbor_mm']!=0 or v['surface']['hits']
            or v['reason']!='new or increasing deck contact during held motion'
            or u['ticks']!=29 or u['requested']!=84 or u['first']!={'deck':29}):
        raise ValueError('unexpected 75 mm phased departure')
    return v['sha256']


def checked_static_stop(parent):
    from audit_pear75_departure import review
    if not __debug__:
        raise ValueError('static audit requires assertions')
    checked(parent/'pear75StaticGroup29.M7YoOBpd/vision/PearCiderBottle_tip/open.json',
            'feec130da9f874d8f0b963e2cbc4a77a4bbc78685fa7cf79a6176f21083d3488')
    v=review(parent,eased=True,stationary=True)
    if (v['sha256']!='3c55c8f1ba38c312963dffc6ef448577d608b97b291ddee10f364542829215d8'
            or v['status']!='departure_stopped' or v['neighbor_mm']!=0 or v['surface']['hits']
            or v['departure']!=dict(ticks=0,rejected_in_plan=True,probe=72)):
        raise ValueError('unexpected static departure result')
    return v['sha256']


def checked_dwell_stop(parent):
    job=parent/'pear75DwellGroup29.m5mZPiF9'
    sources(job,'9ce2d8172efd0b5866bc6ad8bf0ee902f9b036477428442937267de7e5369983')
    checked(job/'vision/PearCiderBottle_tip/open.json',
            '531b15f7ee673f7d09e3e44c99b97540e37f80ba8c39215c0aeec5d72835b2c5')
    digest='ad12f49a5582ce2d25d99a6c1aa0fcbbc09d159862e67d141ca7450df7eb44e9'
    checked(job/'vision/full_shelf_visual_readback.json',digest)
    prior=parent/'pear75DwellVerify29.f4442baa9463'
    checked(prior/'audit_pear75_departure.py',
            'f4442baa9463df98743b05d6143a353c5cf7bb6f7521e4dc27e8e59c4ffcdd28')
    v=json.loads(checked(prior/'audit.log',
            '2ee6ce04b833bc63c4aaaa86fcf38ccda6a20db9315f492430ababc3f0551da6'))
    u=v['departure']
    if (not __debug__ or v['sha256']!=digest or v['status']!='departure_stopped'
            or v['reason']!='new or increasing deck contact during held motion'
            or v['neighbor_mm']!=0 or v['surface']['hits'] or v['recovery_passed']
            or u['ticks']!=109 or u['first']!={'deck':109}
            or u['dwell_ticks']!=80 or u['requested']!=100):
        raise ValueError('unexpected dwell departure result')
    return digest


def checked_lag_stop(parent):
    job=parent/'pear75LagGroup29.29KM62ac'
    sources(job,'dd87145608589b488fb439bad699ec91f42e34a437c424a3cff420c581d9018d')
    checked(job/'vision/PearCiderBottle_tip/open.json',
            'e53cbc7f3e1819856c0d30d8a3401fed7e0ff14c024b7a855b05b0a080429c4f')
    digest='1ed9a54bc62ba4537a2235a39aa467329847610c02287658774cdad4d0f2eeff'
    checked(job/'vision/full_shelf_visual_readback.json',digest)
    prior=parent/'pear75LagVerify29.0e481f98aa3b'
    checked(prior/'audit_pear75_departure.py',
            '0e481f98aa3b39a86e4a18c2c7df6266cfb5b44a51d48fc806f77d1c14e8f46a')
    v=json.loads(checked(prior/'audit.log',
            '87b0e53ffcf677e07efa47f694419db422e7f386075e77b28489d534aafd7d93'))
    u=v['departure']
    if (not __debug__ or v['sha256']!=digest or v['status']!='departure_stopped'
            or v['reason']!='new or increasing deck contact during held motion'
            or v['neighbor_mm']!=0 or v['surface']['hits'] or v['recovery_passed']
            or u['ticks']!=43 or u['first']!={'deck':43} or u['requested']!=84):
        raise ValueError('unexpected lag departure result')
    return digest


def checked_sync_stop(parent):
    job=parent/'pear75SyncGroup29.fWwIaTp3'
    sources(job,'c09c571eede785c33da5fc2442e0878db58034aa09c420d56d89d57389c06041')
    checked(job/'vision/PearCiderBottle_tip/open.json',
            '2876517c052633dbd3fcbc81cfab1996fad6a855cf5a2538fce271b369d2dce2')
    digest='d7f8fc5c3f1dca1db6fa4cbd8381f898a7e76467864440d498720a7202411be3'
    checked(job/'vision/full_shelf_visual_readback.json',digest)
    prior=parent/'pear75SyncVerify29.52839fae2d41'
    checked(prior/'audit_pear75_departure.py',
            '52839fae2d4129ee69adaa5eea1a7aff753a4a873d5acfc28f183c24462baac8')
    v=json.loads(checked(prior/'audit.log',
            '255041ad76fea210f7a9075e3a1df42313bdee65817990ff47e96f71351ac61b'))
    u=v['departure']
    if (not __debug__ or v['sha256']!=digest or v['status']!='departure_stopped'
            or v['reason']!='new or increasing deck contact during held motion'
            or v['neighbor_mm']!=0 or v['surface']['hits'] or v['recovery_passed']
            or u['ticks']!=53 or u['first']!={'deck':53} or u['requested']!=84):
        raise ValueError('unexpected sync departure result')
    return digest


def checked_cubic_stop(parent):
    job=parent/'pear75CubicGroup29.5pvM7HDH'
    sources(job,'3324d0a43c56b31983f0254c88baf35de2efada4b360071aa256c9b58a3ab8f1')
    checked(job/'vision/PearCiderBottle_tip/open.json',
            '98320e861bc3a8354af6a052faee64180aa6fe97f2395f41b4cad51f71586c43')
    digest='d4ed95136952c8d503424d7c6c4eb2ad7787d944fcb78ff3580d5db78460cd94'
    checked(job/'vision/full_shelf_visual_readback.json',digest)
    prior=parent/'pear75CubicVerify29.2d67c346cda0'
    checked(prior/'audit_pear75_departure.py',
            '2d67c346cda0ec679f24bf3ee534d3ccc5d19eb78b91a6fd4f6a390c223b9f92')
    v=json.loads(checked(prior/'audit.log',
            '1323a6c057cb67ab20726a078ecb18655838a34f32d9b9bed88aa55f119a5dbd'))
    u=v['departure']
    if (not __debug__ or v['sha256']!=digest or v['status']!='departure_stopped'
            or v['reason']!='new or increasing deck contact during held motion'
            or v['neighbor_mm']!=0 or v['surface']['hits'] or v['recovery_passed']
            or u['ticks']!=64 or u['first']!={'deck':64} or u['requested']!=84):
        raise ValueError('unexpected cubic departure result')
    return digest


def checked_side_stop(parent):
    job=parent/'pear75SideGroup29.owPkx3Ou'
    sources(job,'8e724ce90de722b8434b8fb21329fdcab1f1ff0d7fce27dfba1ef58d3edf54f7')
    checked(job/'vision/PearCiderBottle_tip/open.json',
            '52d9da4df765eb53fa970c061a98159e5747837c04eda151b0af5e7e76896749')
    digest='c106b40e385881e0f18071f60493d8de53c9e004f2c45d7a66cd03728848a447'
    checked(job/'vision/full_shelf_visual_readback.json',digest)
    prior=parent/'pear75SideVerify29.da93de5e7146'
    checked(prior/'audit_pear75_departure.py',
            'da93de5e71462b0b2a3d8d62330e7dc83ead12121e482d7d0235b0059dd0a40f')
    v=json.loads(checked(prior/'audit.log',
            '868d2c0115d5a1ad6bf53e96605d47078a77fe3a28f677efc36a7c3e9a332d5b'))
    u=v['departure']
    if (not __debug__ or v['sha256']!=digest or v['status']!='departure_stopped'
            or v['reason']!='new or increasing deck contact during held motion'
            or v['neighbor_mm']!=0 or v['surface']['hits'] or v['recovery_passed']
            or u['ticks']!=68 or u['first']!={'deck':68} or u['requested']!=84):
        raise ValueError('unexpected side departure result')
    return digest


def checked_rise_stop(parent):
    checked_side_stop(parent)
    job=parent/'pear75RiseGroup29.oJ9bQjj7'
    sources(job,'bdcc01190ed9a5298fb6b1f966150fb826f39c4b3c957afc4a7a497be80f9916')
    checked(job/'vision/PearCiderBottle_tip/open.json',
            '5cf3af48561d5b692ebc4c5f74e325a908ae9c314272b1274c28321861c6f610')
    digest='a2707158b19cd88c25e91af042771ffa23fbe3f369e8ac8eb9fba64a292658db'
    checked(job/'vision/full_shelf_visual_readback.json',digest)
    prior=parent/'pear75RiseVerify29.8b3896339b81'
    checked(prior/'audit_pear75_departure.py',
            '8b3896339b81fb403315e9468104cd1f7103c95f193306979c4e90f6a88ea275')
    v=json.loads(checked(prior/'audit.log',
            '4ada43ba493c676d94bf89051abd59f25a8d3d12b644d6e4b0b2ebd33b1caae4'))
    u=v['departure']
    if (not __debug__ or v['sha256']!=digest or v['status']!='departure_stopped'
            or v['reason']!='new or increasing deck contact during held motion'
            or v['neighbor_mm']!=0 or v['surface']['hits'] or v['recovery_passed']
            or u['ticks']!=58 or u['first']!={'deck':58} or u['requested']!=84):
        raise ValueError('unexpected rise departure result')
    return digest


def checked_ramp_stop(parent):
    checked_rise_stop(parent)
    job=parent/'pear75RampGroup29.qDeAxNJT'
    sources(job,'f86cb32c876d83595ddd1917dbe09e98743fda6e15eb2e4f70311d05c87f69c3')
    checked(job/'vision/PearCiderBottle_tip/open.json',
            '96ce1a1d02cacba47013ecbb90fbf0b757fcd1e38515dbeaef34ca5ad39d2bf0')
    digest='e8e76d2b7e04866186c4a7776533366d3def21337ed9687df2c337269e024057'
    checked(job/'vision/full_shelf_visual_readback.json',digest)
    prior=parent/'pear75RampVerify29.5d48b9b9c8a2'
    checked(prior/'audit_pear75_departure.py',
            '5d48b9b9c8a25dc9ad122f99abed18b5d9359aff29c277b5c139461ee78df2c4')
    v=json.loads(checked(prior/'audit.log',
            '120b1253ec6fb23ecb6ccfbd7a57188d0126968b7166885a910c498bf6ef8eb0'))
    u=v['departure']
    if (not __debug__ or v['sha256']!=digest or v['status']!='departure_stopped'
            or v['reason']!='new or increasing deck contact during held motion'
            or v['neighbor_mm']!=0 or v['surface']['hits'] or v['recovery_passed']
            or u['preload_ticks']!=80 or u['first_floor'] is not None
            or u['ticks']!=152 or u['first']!={'deck':152} or u['requested']!=100):
        raise ValueError('unexpected ramp departure result')
    return digest


def checked_late_stop(parent):
    checked_ramp_stop(parent)
    job=parent/'pear75LateGroup29.ojSh8SZu'
    sources(job,'ceb9c255fd65e73b304539db983ff46c7ad5fa4ef20f2594b93e8783f162b80a')
    checked(job/'vision/PearCiderBottle_tip/open.json',
            'd7917e64713e203b46344d65270617ffa804649aeb2afa03c14fba7527071dbf')
    digest='d083f0b30f56fb8dc3b293aa015f47ee1dd6a66ae4adcdb3c38d3acf68bdc3f7'
    checked(job/'vision/full_shelf_visual_readback.json',digest)
    prior=parent/'pear75LateVerify29.cc1254ca9078'
    checked(prior/'audit_pear75_departure.py',
            'cc1254ca90781f712a8a44efd6c2f40e858570cecb48a3f978ea8d633bf6906d')
    v=json.loads(checked(prior/'audit.log',
            'cc0931abd144117d0ec473c65c11aab2315f98accb65ff7831b1863d0d7e139c'))
    u=v['departure']
    if (not __debug__ or v['sha256']!=digest or v['status']!='departure_stopped'
            or v['reason']!='new or increasing deck contact during held motion'
            or v['neighbor_mm']!=0 or v['surface']['hits'] or v['recovery_passed']
            or u['preload_ticks']!=80 or u['first_floor'] is not None
            or u['ticks']!=154 or u['first']!={'deck':154} or u['requested']!=100):
        raise ValueError('unexpected late departure result')
    return digest


def calibrate(hold,shelf,target,before,settled,nominal,search,model,out,*,root,planner,long_fixture):
    from can_planner_screen import scan
    from tonic_aperture import stationary_readback
    stage = os.environ['SIM_PEAR75_STAGE']
    if not __debug__ or long_fixture!=0 or out.name!='PearCiderBottle_tip' or stage not in ('stationary','slow','sweep','open'):
        raise ValueError('unexpected 75 mm stage')
    tracked = None
    hold_digest = os.getenv('SIM_PEAR75_HOLD')
    if hold_digest is not None and (stage!='open' or hold_digest!=checked_open(root/'audits/recovery_v02')['sha256']):
        raise ValueError('unverified 75 mm hold request')
    if 'SIM_PEAR75_LIFT' in os.environ and (not hold_digest
            or os.environ['SIM_PEAR75_LIFT']!=checked_hold(root/'audits/recovery_v02')['open_sha']):
        raise ValueError('unverified 75 mm lift request')
    if 'SIM_PEAR75_EASE' in os.environ and ('SIM_PEAR75_LIFT' not in os.environ
            or os.environ['SIM_PEAR75_EASE']!=checked_departure_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm ease request')
    if 'SIM_PEAR75_PHASE' in os.environ and ('SIM_PEAR75_EASE' not in os.environ
            or os.environ['SIM_PEAR75_PHASE']!=checked_ease_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm phase request')
    if 'SIM_PEAR75_LEAD' in os.environ and ('SIM_PEAR75_PHASE' not in os.environ
            or os.environ['SIM_PEAR75_LEAD']!=checked_phase_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm shoulder request')
    if 'SIM_PEAR75_CUBIC' in os.environ and (
            'SIM_PEAR75_PHASE' not in os.environ
            or any('SIM_PEAR75_'+k in os.environ for k in ('STATIC','LEAD','DWELL','LAG','SYNC'))
            or os.environ['SIM_PEAR75_CUBIC']!=checked_sync_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm cubic timing')
    if 'SIM_PEAR75_SIDE' in os.environ and ('SIM_PEAR75_CUBIC' not in os.environ
            or os.environ['SIM_PEAR75_SIDE']!=checked_cubic_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm lateral correction')
    if 'SIM_PEAR75_RISE' in os.environ and ('SIM_PEAR75_SIDE' not in os.environ
            or os.environ['SIM_PEAR75_RISE']!=checked_side_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm rise correction')
    if 'SIM_PEAR75_RAMP' in os.environ and ('SIM_PEAR75_SIDE' not in os.environ
            or 'SIM_PEAR75_RISE' in os.environ
            or os.environ['SIM_PEAR75_RAMP']!=checked_rise_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm ramp')
    if 'SIM_PEAR75_LATE' in os.environ and ('SIM_PEAR75_RAMP' not in os.environ
            or os.environ['SIM_PEAR75_LATE']!=checked_ramp_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm late correction')
    if 'SIM_PEAR75_FLEX' in os.environ and ('SIM_PEAR75_LATE' not in os.environ
            or os.environ['SIM_PEAR75_FLEX']!=checked_late_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm wrist flex timing')
    if 'SIM_PEAR75_SYNC' in os.environ and (
            'SIM_PEAR75_PHASE' not in os.environ
            or any('SIM_PEAR75_'+k in os.environ for k in ('STATIC','LEAD','DWELL','LAG'))
            or os.environ['SIM_PEAR75_SYNC']!=checked_lag_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm shoulder sync')
    if 'SIM_PEAR75_LAG' in os.environ and (
            'SIM_PEAR75_PHASE' not in os.environ or 'SIM_PEAR75_STATIC' in os.environ
            or 'SIM_PEAR75_LEAD' in os.environ or 'SIM_PEAR75_DWELL' in os.environ
            or os.environ['SIM_PEAR75_LAG']!=checked_dwell_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm shoulder lag')
    if 'SIM_PEAR75_DWELL' in os.environ and (
            'SIM_PEAR75_PHASE' not in os.environ or 'SIM_PEAR75_STATIC' in os.environ
            or 'SIM_PEAR75_LEAD' in os.environ
            or os.environ['SIM_PEAR75_DWELL']!=checked_static_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm dwell')
    if 'SIM_PEAR75_STATIC' in os.environ and (
            'SIM_PEAR75_EASE' not in os.environ or 'SIM_PEAR75_PHASE' in os.environ
            or 'SIM_PEAR75_LEAD' in os.environ
            or os.environ['SIM_PEAR75_STATIC']!=checked_phase_stop(root/'audits/recovery_v02')):
        raise ValueError('unverified 75 mm stationary control')
    if stage=='open':
        proof = checked_sweep(root/'audits/recovery_v02')
        if os.environ.get('SIM_PEAR75_PROOF')!=proof['sha256']:
            raise ValueError('changed 75 mm paired sweep after queue check')
        tracked = []
    row,expected = reference(root/'audits/recovery_v02')
    paths = []
    report = scan(hold,shelf,target,before,settled,nominal,search,model,out,
                  root=root,planner=planner,long_fixture=0,calibration=paths,tracked=tracked)
    if (tuple(report[k] for k in ('entry_deg','tilt_deg','setback_m','band_m','additional_grid_um'))!=(56.25,-6,.023,.075,10)
            or len(paths)!=2 or any(not abs(p[2]-.034)<1e-8 for p in paths)
            or json.loads(json.dumps(report['routes'],allow_nan=False))!=expected['routes']):
        raise ValueError('changed 75 mm planner evidence')
    if stage in ('sweep','open'):
        from tonic_aperture import sweep_paths
        packet,summary = slow_packet(root/'audits/recovery_v02')
        result = sweep_paths(paths,report,packet,summary,out,slow=True)
        if stage=='sweep':
            return result
        if len(tracked)!=2 or result['sweeps']!=proof['sweeps']:
            raise ValueError('changed 75 mm approach paths')
        from tonic_aperture import guarded_approach
        from radial_pose import RadialProfile
        from full_shelf_visual_probe import package_asset
        profile = RadialProfile.from_glb(package_asset(root/'shelf_recovery_assets_v01','PearCiderBottle'))
        return guarded_approach(hold,shelf,target,before,settled,nominal,search,profile,out,
                                root,result,paths,tracked,proof['sha256'],proof,slow=True,hold75=hold_digest)
    if stage=='slow':
        from audit_pear_open import review
        parent = root/'audits/recovery_v02'
        old,summary = stationary(parent)
        stop = review(parent)
        if stop['steps']!=7 or stop['reason']!='open path tracking' or old['reference']!=row['sha256']:
            raise ValueError('unexpected prior calibration or tracking stop')
        # The old tracking stop explains the slower ramp, not a clearance for this path.
        report.update(previous_stop=stop['sha256'],calibration75=summary['sha256'],
                      previous_sweep='4b78a7ce1187114a302229ff066b489840133a7df14745f1b9dea672dc340ea2')
        return stationary_readback(hold,shelf,target,out,paths,report,row,slow=True)
    return stationary_readback(hold,shelf,target,out,paths,report,row)
