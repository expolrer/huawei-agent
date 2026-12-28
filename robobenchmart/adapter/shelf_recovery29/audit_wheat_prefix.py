"""Offline comparison of the preset wheat approach; never a recovery verdict."""
from pathlib import Path
import hashlib
import json
import numpy as np


def compare(base, current):
    name='WheatBeerCan_tip'
    reference=(base/'full_shelf_visual_readback.json').read_bytes()
    if hashlib.sha256(reference).hexdigest()!='e32eb520763f6d4095ea2c4d33a21a0ec9a80912366fdf008532a09c9c62ca21':
        raise ValueError('changed open reference')
    original=json.loads(reference)
    doc=json.loads((current/'full_shelf_visual_readback.json').read_bytes())
    old,=original['trials']
    new,=doc['trials']
    v=new['active_view']
    if (doc['loaded_product_actors']!=108 or doc['row_gap3']['counts']!=[36]*3
            or doc['aligned_stations_sha256']!=original['aligned_stations_sha256']
            or new['disturbance_source']!='centered_rest_fixture'
            or any(new[k]!=old[k] for k in ('case','station','slot','shelf_from_world','imposed_disturbance'))
            or v['approach_commands']!=202 or any(v[k]!=old['active_view'][k] for k in
                ('trajectory_sha256','sweep_sha256','wheat_arrival','wheat_measured_sweep',
                 'preclose_pad_geometry','visual_checkpoints','close_range_wrist_witness'))):
        raise ValueError('different fixture or approach')
    files=[p for p in (base/name).glob('*.npz') if p.name!='pad_audit.npz']
    if len(files)!=17 or any(p.read_bytes()!=(current/name/p.name).read_bytes() for p in files):
        raise ValueError('changed observations')
    c=json.loads((current/name/'recovery_contacts.json').read_bytes())
    if c['hz']!=100 or c['disturbance_steps']!=800 or c['steps']<1010:
        raise ValueError('invalid clock')
    with np.load(base/name/'pad_audit.npz') as a,np.load(current/name/'pad_audit.npz') as b:
        if (a['poses'].shape!=(1010,3,4,4) or b['poses'].shape!=(c['steps'],3,4,4)
                or not np.isfinite(b['poses']).all() or b['gaps'].shape!=(c['steps'],2)
                or not np.isposinf(a['gaps']).all()):
            raise ValueError('incomplete approach audit')
        for k in ('left','right','target','poses','gaps'):
            actual=b[k][:1010] if k in ('poses','gaps') else b[k]
            np.testing.assert_array_equal(a[k],actual)
    return dict(prefix_ticks=1010,observations=len(files),status=v['status'],reason=v.get('reason'),
                closure_commands=v['closure_commands'],held=v['held_confirmed'],motion_authorized=False)


def verify(parent):
    root=parent/'wheatResume96.qBPpwwsX'
    def checked(path,digest):
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('changed wheat evidence: '+str(path))
        return data
    manifest=checked(root/'source.sha256','058fe5a4c60cbcf1f54e92b5da3323589aba782abf3e8e4ac922cb2bdad72bc6')
    for line in manifest.decode().splitlines():
        digest,name=line.split()
        checked(root/name,digest)
    current=root/'vision'
    raw=checked(current/'full_shelf_visual_readback.json','d6462540e44a9b41282f82ea430a814d74a52960e986c152d76d0a863f8ca01c')
    compare(parent/'finePadEntryWheat96.oiRudwFs/vision',current)
    v=json.loads(raw)['trials'][0]['active_view']
    c=v['contact_verdict']
    if (v['status']!='grasp_confirmed_without_lift' or not v['held_confirmed']
            or v['peak_neighbor_m']!=0 or v['closure_commands']!=82 or v['held_tail']!=[True]*8
            or not v['encoder_closure']['latched'] or v['encoder_closure']['hold_commands']!=14
            or c['steps']!=1420 or c['hz']!=100 or c['disturbance_steps']!=800
            or c['initial_collisions'] or c['disturbance_collisions'] or c['collisions']
            or c['surface']!=dict(steps=2220,tests=5751,hits=[])):
        raise ValueError('wheat closure not verified')
    trace=v['closure_contact_trace']
    if len(trace)!=82 or not all(row['held'] and row[side]['passes_grasp_check']
            and .35<=row[side]['force_n']<=50 for row in trace[-8:] for side in ('left','right')):
        raise ValueError('missing two-pad hold')
    return v


def check_routes(d):
    offsets=[]
    for key in ('drive','measured'):
        record=d[key]
        path=np.asarray(record['path'],dtype=float)
        origin=np.asarray(record['origin'],dtype=float)
        if (origin.shape!=(7,) or path.ndim!=2 or path.shape[1]!=7 or not 1<=len(path)<=300
                or not np.isfinite(path).all() or not np.isfinite(origin).all()):
            raise ValueError('invalid lift path')
        speed=np.diff(np.vstack((origin,path)),axis=0)*20
        accel=np.diff(np.vstack((np.zeros(7),speed,np.zeros(7))),axis=0)*20
        if (abs(speed).max()>.9 or abs(accel).max()>2.5
                or record['shelf_arm_frames']['status']!='shelf_arm_frames_passed'
                or [p['lateral_mm'] for p in record['payload']]!=[0,1,-1]
                or not all(p['samples']>0 for p in record['payload'])):
            raise ValueError('invalid lift dynamics or coverage')
        offsets.append(path-origin)
    if (offsets[0].shape!=offsets[1].shape or abs(offsets[0]-offsets[1]).max()>=1e-12
            or abs(origin-np.asarray(d['drive']['origin'])).max()>.004):
        raise ValueError('drive and measured trajectories differ')
    return path


def check_departure(v):
    d=v['departure']
    rows=d['steps']
    path=check_routes(d)
    n=len(rows)*5
    c=v['contact_verdict']
    if (v['status']!='wheat_lift_only' or d['status']!='lift_only'
            or d['fixed']['status']!='visible_target_pose_confirmed'
            or d['wrist']['status']!='wrist_pose_confirmed_against_offsets'
            or len(path)!=len(rows)-12 or not 0<=d['peak_ns']<=.5
            or d['substeps']!=n or d['contacts']!=[2]*n
            or c['steps']!=1420+n or c['hz']!=100 or c['disturbance_steps']!=800
            or c['collisions'] or c['initial_collisions'] or c['disturbance_collisions']
            or c['surface']['steps']!=2220+n or c['surface']['hits'] or v['peak_neighbor_m']!=0):
        raise ValueError('incomplete guarded lift')
    forces=[]
    for i,row in enumerate(rows):
        a=row['audit']
        q=np.asarray(row['arm'])
        if (a['substep']!=5*(i+1) or not 0<=a['slip_m']<=.003 or not 0<=a['tilt_change_deg']<=3
                or q.shape!=(7,) or not np.isfinite(q).all()
                or abs(q-path[min(i,len(path)-1)]).max()>.004):
            raise ValueError(f'bad tracking at {i}')
        for side in ('left','right'):
            pad=row['forces'][side]
            if not pad['passes_grasp_check'] or not .5<=pad['force_n']<=50:
                raise ValueError(f'bad {side} pad at {i}')
            forces.append(pad['force_n'])
    last=d['last']
    if (last!=rows[-1]['audit'] or not .006<=last['rise_m']<=.012
            or not 40<=last['continuous_clear_substeps']<=n
            or any(r['audit']['touching_deck'] for r in rows[-8:])):
        raise ValueError('no sustained clearance')
    return dict(lift_ticks=n,rise_mm=1000*last['rise_m'],peak_sample_n=max(forces),
                recovery_verified=False,motion_authorized=False)


def verify_lift(parent):
    ref=verify(parent)
    root=parent/'wheatLift96.5oGAvlvV'
    manifest=(root/'source.sha256').read_bytes()
    if hashlib.sha256(manifest).hexdigest()!='5d82c42a0fce32be01d1dd2972721bb4a350e37e481497861564a5c28981e672':
        raise ValueError('lift manifest changed')
    for line in manifest.decode().splitlines():
        digest,name=line.split()
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    current=root/'vision'
    compare(parent/'finePadEntryWheat96.oiRudwFs/vision',current)
    raw=(current/'full_shelf_visual_readback.json').read_bytes()
    v=json.loads(raw)['trials'][0]['active_view']
    if any(v[k]!=ref[k] for k in ('closure_commands','closure_admission','encoder_closure',
                                 'closure_contact_trace','held_tail')):
        raise ValueError('wheat closure differs')
    return dict(check_departure(v),sha256=hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    print(compare(Path('finePadEntryWheat96.oiRudwFs/vision'),Path('wheatResume96.qBPpwwsX/vision')))
