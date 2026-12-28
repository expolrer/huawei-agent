"""Read-only comparison of bottle return screens. No motion commands."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from full_shelf_recipe_close96 import SEAT_PROOFS, checked_landing_row
from inspect_rest_hover import trace_delta
from shared_wall_batch import clean_contact_history


def audit(reference, candidate, ring=True):
    old,new=[(p/'vision/full_shelf_visual_readback.json').read_bytes() for p in (reference,candidate)]
    a,b=map(json.loads,(old,new))
    ref,=a['trials']
    t,=b['trials']
    sku=t['case']
    digest,slot,n,_=SEAT_PROOFS[sku]
    assert hashlib.sha256(old).hexdigest()==digest
    assert ref['case']==sku and ref['slot']==t['slot']==slot
    assert a['aligned_stations_sha256']==b['aligned_stations_sha256']
    assert b['loaded_product_actors']==108 and b['row_gap3']['counts']==[36]*3
    assert t['disturbance_source']=='centered_rest_fixture'
    for k in ('shelf_from_world','nominal_box_shelf_m'):
        np.testing.assert_allclose(ref[k],t[k],atol=1e-6,rtol=0)
    for k,x in ref['station'].items():
        if k!='max_readback_errors':
            assert t['station'][k]==x
    e=t['station']['max_readback_errors']
    assert 0<=e['joint_max_abs']<=1e-5 and 0<=e['base_translation_m']<=1e-5 and 0<=e['base_rotation_deg']<=.002
    h=t['hold']
    assert h['physics_steps']==160 and 0<=h['station_joint_max_abs']<=.00025
    assert 0<=h['base_max_m']<=.00025 and 0<=h['base_max_deg']<=.03 and 0<=h['arm_tracking_max_rad']<=.015
    prior,v=ref['active_view'],t['active_view']
    assert clean_contact_history(v) and v['load_cap_n']==50 and v['status']=='yogurt_held_hover'
    for k in ('rest_encoder_pilot_sha','rest_carry_sha','return_sha','contact_plan_sha'):
        assert prior[k] and prior[k]==v[k]
    diff=trace_delta(prior['return_trace'],v['return_trace'])
    assert diff['samples']==n and diff['max_command_rad']<=1e-6 and diff['max_encoder_rad']<=1e-5 and diff['max_force_n']<=.1
    p=v['return_preview']
    if ring:
        assert reference.resolve()!=candidate.resolve() and p['hover_midpoint_m']==.0005
        assert p['ring_preview_sha']=={
            'SakeBottle':'04377c9a20a096e5f8fa3ba416a9a88db1fc87823de030f41f74f30d9cf1b566',
            'PearCiderBottle':'66f5bc176651571ee56d0f64551e38de309548ba437ed35049cf0349b15b72d4'}[sku]
    fits=[p['hover_joint_refit'],p['hover']['refinement']]
    assert all(f['status']=='held_profile_consistent' for f in fits)
    s=v['bottle_hover_screen']
    assert s['status']=='seat_screened_only' and s['motion_authorized'] is False
    d=s['descent']
    assert 'blocked' not in d and d['commands']>0
    for lane in ('drive_lane','measured_lane'):
        assert d[lane]['status']=='shelf_arm_frames_passed' and d[lane]['samples']==2*d['commands']+1
    row=checked_landing_row(s['plan'])
    assert row['retreat_candidates'][-1]['checks'][-1]['clear']
    # Ground truth is scored after all checks, never used for planning.
    errors=[1000*(f['pose'][2][3]-p['hover_audit_only'][2][3]) for f in fits]
    return dict(case=sku,sha=hashlib.sha256(new).hexdigest(),prefix=diff,height_errors_mm=errors,
                descent=d['commands'],drop_mm=s['drop_m']*1000,preview_only=True)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False))
