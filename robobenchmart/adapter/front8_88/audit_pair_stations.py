"""Read-only station and preparation differences, including rejected episodes."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation


def checked(path,key):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=key:
        raise ValueError(path)
    return raw


def read(path):
    return json.loads(path.read_bytes())


def inspect(root, run='matched_base03'):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert run in ('matched_base03','fixed_base01','fixed_route01','fixed_route02')
    base=root/'front400_v2/dev_controls'/run
    original=base.parent/'matched_base03'
    plan=json.loads(checked(original/'protocol.json','821cef2b4703617b447e48d77f51780da10637f5f7c5083ec44e8fedcfd18870'))
    fixed=base!=original
    if fixed:
        current=read(base/'protocol.json')
        assert current['development_only'] and all(current[k]==plan[k] for k in ('rows','conditions'))
        if run=='fixed_route02':
            prior=json.loads(checked(base.parent/'fixed_route01/protocol.json',
                'd8db3f7ca4a1cc095213cd79f9d0e0410137ff1ac7f5695ed655fec0c3ee072f'))
            code=root/'resume26.MgMcLl1E'
            manifest=checked(code/'resume.sha256','a7d428bbb34318c01d3e5bac3d2f88ac57d1767012709a9801cf44026f481bc9')
            for line in manifest.decode().splitlines():
                digest,name=line.split()
                checked(code/name,digest)
            for key,name in [('worker','dev_pair_worker.py'),('launcher','repair_fresh.py'),('matched_plan','next_plan.py')]:
                prior[key]=hashlib.sha256((code/name).read_bytes()).hexdigest()
            assert current==prior
    poses=json.loads(checked(root/'aligned_stations.json','f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878'))['poses']
    archive=json.loads(checked(root/'reference96/recovery_v01/shelf_calibration.json',
        '2d798aa609a21668c2d468d859be68ecc6621f3a0fbd58f8dc73fe0784d10971'))['profiles']
    ep=root/'episode-000-agl3qvy9/ep_000.npz'
    checked(ep,'62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070')
    with np.load(ep) as demo:
        prep=demo['action'][:86]
        goal=demo['state'][86]
        reference=demo['state'][:87,:7].astype(float)
        np.testing.assert_allclose(demo['stamp_s'][:87],np.arange(87)/20,rtol=0,atol=1e-6)
    bias=np.random.default_rng(881000).uniform(-1,1,4)*[.015,.012,np.deg2rad(1),.008]
    for i,j in enumerate(plan['rows']):
        assert j['id']==i and j['seed']==2026150000+i and j['split']=='transfer_dev'
        ds=[base/c/'lift8'/f'{i:03}' for c in plan['conditions']]
        if not all((d/'result.json').exists() for d in ds):
            continue
        rng=np.random.default_rng(j['seed'])
        delta=rng.uniform(-1,1,2)*[.006,.002]
        err=bias+rng.uniform(-1,1,4)*[.001,.001,np.deg2rad(.05),.001]
        s=poses[(j['level']-2)*12+j['column']-1]
        p=s['profile']
        old=archive[s['case']]
        for field in ('trace_sha256','result_sha256','measured_arm_rad','measured_jaw_m','arm_rad'):
            assert p[field]==old[field],(s['case'],field)
        def station(profile):
            yaw=Rotation.from_quat(np.roll(profile['base_world_quaternion_wxyz'],-1)).as_euler('ZYX',degrees=True)[0]
            return np.array([*profile['base_world_xyz'][:2],profile['lift_m'],yaw])*[1000,1000,1000,1]
        historical,aligned=station(old),station(p)
        rows=[]
        for scale,d in enumerate(ds,1):
            st=read(d/'station.json')
            assert st['job']==j and st['lock']['trace_sha256']==p['trace_sha256']
            assert st['lock']['arm_joints']==s['dataset_station']['arm_joints']
            np.testing.assert_array_equal(st['lock']['arm_reference_rad'],p['measured_arm_rad'])
            np.testing.assert_allclose(st['errors'],err,rtol=0,atol=1e-12)
            np.testing.assert_array_equal(read(d/'alignment.json')['variation_m'],delta*scale)
            log=(d.parents[1]/(d.name+'.log')).read_text().splitlines()
            line,=[x for x in log if x.startswith('foot correction [')]
            corr=np.fromstring(line.split('[')[1].split(']')[0],sep=' ')
            assert corr.shape==(3,) and np.isfinite(corr).all()
            xy=p['base_world_xyz'][:2]+corr[:2]+err[:2]
            lift=p['lift_m']+corr[2]+err[3]
            free_lift=lift
            if fixed:
                nominal=read(original/plan['conditions'][0]/'lift8'/d.name/'station.json')
                assert nominal['job']==j and nominal['errors']==st['errors']
                lift=nominal['lock']['lift_reference_m']
                assert lift==st['lock']['lift_reference_m']
            if not fixed or scale==1:
                assert abs(st['lock']['lift_reference_m']-free_lift)<=5.01e-9
            rot=Rotation.from_rotvec([0,0,err[2]])*Rotation.from_quat(np.roll(p['base_world_quaternion_wxyz'],-1))
            with np.load(d/'movie.npz') as m,np.load(d/'post_step.npz') as z:
                np.testing.assert_array_equal(m['action'][:86],prep)
                idle=m['state'][0]
                body=np.vstack([z['before'],z['after'][:,8:]]).astype(float)
                arm=z['after'][:86,:7].astype(float)
                jaw=np.r_[idle[7],z['after'][:86,7]].astype(float)
                approach_jaw=float(jaw[-1])
                np.testing.assert_array_equal(m['state'][:87,7],jaw)
                np.testing.assert_array_equal(m['state'][1:87,:7],arm)
                assert arm.shape==(86,7) and np.isfinite(body).all() and np.isfinite(arm).all()
                start=read(d/'start.json')
                assert start['case']==s['case'] and start['actor']==j['actor'] and start['start']==86
                np.testing.assert_array_equal(arm[-1],start['start_q'])
                np.testing.assert_allclose(z['after'][85,:8],goal,atol=1e-5,rtol=0)
            turns=Rotation.from_quat(np.roll(body[:,-4:],-1,axis=1))
            row=dict(id=i,seed=j['seed'],sku=j['sku'],level=j['level'],column=j['column'],scale=scale,
                     station_sha=p['trace_sha256'],handoff=read(d/'result.json')['passed'],
                     object_dx_mm=delta[0]*1000*scale,object_dy_mm=delta[1]*1000*scale,
                     base_x_m=body[0,3],base_y_m=body[0,4],yaw_deg=turns[0].as_euler('ZYX',degrees=True)[0],
                     lift_mm=body[0,2]*1000,planned_dx_mm=err[0]*1000,planned_dy_mm=err[1]*1000,
                     planned_yaw_deg=np.rad2deg(err[2]),planned_lift_mm=err[3]*1000,
                     foot_dx_mm=corr[0]*1000,foot_dy_mm=corr[1]*1000,foot_dz_mm=corr[2]*1000,
                     xy_error_mm=np.linalg.norm(body[:,3:5]-xy,axis=1).max()*1000,
                     rotation_error_deg=np.rad2deg((rot.inv()*turns).magnitude().max()),
                     lift_error_mm=abs(body[:,2]-lift).max()*1000,
                     xy_drift_mm=np.linalg.norm(body[:,3:5]-body[0,3:5],axis=1).max()*1000,
                     rotation_drift_deg=np.rad2deg((turns[0].inv()*turns).magnitude().max()),
                     lift_drift_mm=abs(body[:,2]-body[0,2]).max()*1000,
                     idle_error_deg=np.rad2deg(abs(idle[:7]-p['measured_arm_rad']).max()),
                     approach_error_deg=np.rad2deg(abs(arm[-1]-goal[:7]).max()))
            # The shared command trace is Coke's, but standby is station-specific.
            trajectory=np.vstack([idle[:7],arm])
            # Body row zero precedes the first command; row 86 follows command 85.
            for frame_id in (0,86):
                actual=np.r_[body[frame_id,[3,4,2]]*1000,turns[frame_id].as_euler('ZYX',degrees=True)[0]]
                for tag,values in [('archive',historical),('aligned',aligned),
                                   (f'frame{frame_id}',actual),(f'frame{frame_id}_minus_archive',actual-historical),
                                   (f'frame{frame_id}_minus_aligned',actual-aligned)]:
                    for axis,value in zip(('x_mm','y_mm','lift_mm','yaw_deg'),values,strict=True):
                        if axis=='yaw_deg' and '_minus_' in tag:
                            value=(value+180)%360-180
                        row[f'{tag}_{axis}']=value
            row['idle_jaw_minus_archive_mm']=1000*(float(idle[7])-old['measured_jaw_m'])
            row['approach_jaw_minus_demo_mm']=1000*(approach_jaw-goal[7])
            deviation=abs(trajectory-reference).max(axis=1)
            assert np.isfinite(deviation).all()
            outside=np.flatnonzero(deviation>.001)
            row.update(run=run,lift_override_mm=(lift-free_lift)*1000 if fixed else 0.,
                       coke_idle_deg=np.rad2deg(deviation[0]),
                       coke_last_over_1mrad=int(outside[-1]) if len(outside) else -1,
                       coke_max_after_1s_deg=np.rad2deg(deviation[20:].max()))
            for k in range(7):
                row[f'idle_J{k+1}_rad']=idle[k]
                row[f'approach_J{k+1}_rad']=arm[-1,k]
            rows.append((row,trajectory,body[:87],jaw))
        diff=abs(rows[0][1]-rows[1][1])
        frame,joint=np.unravel_index(diff.argmax(),diff.shape)
        a,b=(item[2] for item in rows)
        ra,rb=(Rotation.from_quat(np.roll(x[:,-4:],-1,axis=1)) for x in (a,b))
        metrics=dict(xy_mm=1000*np.linalg.norm(a[:,3:5]-b[:,3:5],axis=1),
                     orientation_deg=np.rad2deg((ra.inv()*rb).magnitude()),
                     jaw_mm=1000*abs(rows[0][3]-rows[1][3]))
        for row,_,_,_ in rows:
            for key,values in metrics.items():
                assert values.shape==(87,) and np.isfinite(values).all()
                row['pair_max_'+key]=values.max()
                row['pair_peak_frame_'+key]=int(values.argmax())
            row.update(pair_max_rad=diff.max(),pair_after_cmd=frame,pair_joint=joint+1,
                       pair_at86_rad=diff[-1].max(),prep_over_limit=bool(diff.max()>1e-5),
                       pair_lift_max_mm=abs(rows[0][2][:,2]-rows[1][2][:,2]).max()*1000)
            yield row


def stages(root,rows,run='matched_base03'):
    from collections import Counter
    base=root/'front400_v2/dev_controls'/run
    conditions=read(base/'protocol.json')['conditions']
    counts={}
    for r in rows:
        scale=r['scale']
        d=base/conditions[scale-1]/'lift8'/format(r['id'],'03')
        result=read(d/'result.json')
        with np.load(d/'movie.npz') as movie,np.load(d/'post_step.npz') as post:
            n=len(post['after'])
            held=movie['held'][86:n]
            gap=movie['clearance'][86:n]
            assert held.dtype==bool and len(held)==len(gap)==n-86 and np.isfinite(gap).all()
            assert len(movie['action'])-n in (0,1)
            if r['handoff']:
                assert (d/'terminal.json').exists() and n==len(movie['action'])
                assert held[-6:].all() and gap[-6:].min()>=.017
            def six(a):
                return len(a)>=6 and bool(np.lib.stride_tricks.sliding_window_view(a,6).all(axis=1).any())
            c=counts.setdefault((r['sku'],scale),Counter())
            c['pairs']+=1
            if r['prep_over_limit']:
                c['excluded']+=1
                continue
            c['eligible']+=1
            c['held6']+=int(six(held))
            c['exit6']+=int(six(held & (gap>=.017)))
            c['handoff']+=int(r['handoff'])
            if not r['handoff']:
                trace=[json.loads(line) for line in (d/'trace.jsonl').read_text().splitlines()]
                attach=next((x['step'] for x in trace if x['attached']),None)
                reason=result['reason']
                kind=('neighbor' if 'target_neighbor' in reason else
                      'planner_collision' if reason.startswith('New/recurrent') else 'other')
                c[kind]+=1
                print(r['id'],scale,r['sku'],kind,'attempt_after_attach',
                      None if attach is None else trace[-1]['step']-attach+1,file=sys.stderr)
    keys='pairs excluded eligible held6 exit6 handoff neighbor planner_collision other'.split()
    for (sku,scale),c in sorted(counts.items()):
        assert c['handoff']<=c['exit6']<=c['held6']<=c['eligible']
        yield dict(sku=sku,scale=scale,**{k:c[k] for k in keys})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='matched_base03')
    parser.add_argument('--stages',action='store_true')
    args=parser.parse_args()
    rows=list(inspect(Path.cwd(),args.run))
    if args.stages:
        rows=list(stages(Path.cwd(),rows,args.run))
    output=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    output.writeheader()
    output.writerows(rows)
