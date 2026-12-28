import csv, hashlib, json, os, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import full_shelf_visual_probe as probe
from shelf_base_repair import install
from probe_disturbance import StationHold
from dataset_station import dataset_reset
import collect_depth_grasp_pilot as pilot

root=Path(__file__).resolve().parent.parent
ref=root/'reference96'
assets=ref/'shelf_recovery_assets_v01'
published=ref/'data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work'
os.environ.update(CONTACT_PROFILE='1',CONTACT_SECTIONS='1',CONTACT_ASSETS=str(assets/'RoboBenchMart/assets/preprocessed'),
                  ROBOBENCHMART_ROOT=str(assets/'RoboBenchMart'))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def trial(env,shelf,products,record,key,profile,*args,**kw):
    from transforms3d.quaternions import mat2quat
    from scipy.spatial.transform import Rotation
    import collect_fixed_arm as c, mplib, sapien, guards
    from frame_consistent_planner import FrameConsistentPlanner
    from unified_transport_math import safe_reference_targets
    pilot.mplib,pilot.sapien,pilot.mat2quat=mplib,sapien,mat2quat
    pilot.FrameConsistentPlanner=FrameConsistentPlanner
    pilot.safe_reference_targets=safe_reference_targets
    pilot.collect=c
    pilot.contact_depths=guards.contact_depths
    pilot.validate_contact_escape=guards.validate_contact_escape
    assert len(products)==108 and record['actor']==job['actor'] and env.unwrapped.control_freq==20
    gap,refgap=[json.loads((p/'row_gap3.json').read_bytes()) for p in (out,root)]
    assert gap['counts']==refgap['counts']==[36,36,36]
    assert gap['rows'].keys()==refgap['rows'].keys()
    for name,row in gap['rows'].items():
        assert row.keys()==refgap['rows'][name].keys()
        for k,v in row.items():
            np.testing.assert_allclose(v,refgap['rows'][name][k],rtol=0,atol=1e-9,equal_nan=False)
    for f in (root/'scene').rglob('*'):
        if f.is_file() and f.suffix!='.yaml':
            assert sha(f)==sha(out/f.relative_to(root)),f
    assert (out/'fetch_basket_lift800.urdf').read_bytes().replace(str(ref).encode(),b'REF')==(root/'fetch_basket_lift800.urdf').read_bytes().replace(b'/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96',b'REF')
    reference=root/'episode-000-agl3qvy9/ep_000.npz'
    assert sha(reference)=='62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070'
    with np.load(reference) as old:
        start,finish=old['state'][[86,265],:7]
        entry=old['action'][12:86,:7]
    rng=np.random.default_rng(job['seed'])
    err=rng.uniform(-1,1,4)*[.015,.012,np.deg2rad(1),.008]
    profile=dict(profile)
    profile['base_world_xyz']=(np.array(profile['base_world_xyz'])+np.r_[err[:2],0]).tolist()
    q=Rotation.from_quat(np.roll(profile['base_world_quaternion_wxyz'],-1))
    profile['base_world_quaternion_wxyz']=np.roll((Rotation.from_rotvec([0,0,err[2]])*q).as_quat(),1).tolist()
    profile['lift_m']+=err[3]
    lock=dataset_reset(env,profile)
    hold=StationHold(env)
    for _ in range(60):hold.step()
    obs=env.unwrapped.get_obs()
    target=products[record['actor']]
    slot=pilot.transform(target.pose)
    (work/'station.json').write_text(json.dumps(dict(job=job,errors=err.tolist(),lock=lock)))
    class Capture(pilot.Capture):
        def monitor(self):
            super().monitor()
            for co in self.unwrapped.scene.get_contacts():
                x,y=[getattr(v,'entity',v).name for v in co.bodies]
                if y in self.target:x,y=y,x
                if x in self.target and y in self.neighbors and any(np.linalg.norm(v.impulse)>5e-4 for v in co.points):
                    self.contacts.add(('target_neighbor',x,y))
        def read(self,cmd):
            frame=super().read(cmd)
            for label,camera in [('head',c.HEAD_CAMERA),('wrist',c.WRIST_CAMERA)]:
                self.frames.setdefault(label+'_rgb',[]).append(c.as_numpy(self.obs['sensor_data'][camera]['rgb'])[0].copy())
            return frame
        def tick(self,q,g):
            super().tick(q,g)
            if self.contacts or self.events[-1]['target_neighbor_contact'] or self.max_base_drift>.001 or self.max_lift_drift>.001:
                raise pilot.Rejected('station or neighbor guard '+str(self.contacts))
        def __exit__(self,*args):
            super().__exit__(*args)
            if self.frames.get('head_rgb'):
                np.savez(work/'movie.npz',**{k:self.frames[k] for k in ('head_rgb','wrist_rgb','phase','state','action')},
                        held=[e['held'] for e in self.events], clearance=[e['clearance_m'] for e in self.events])
    original=pilot.connected_insert
    def bridge(a,b):
        d=np.max(abs(a-b))
        n=max(10,int(np.ceil(20*max(1.9*d/.65,np.sqrt(6*d/1.75)))))
        u=np.linspace(0,1,n+1)[1:,None]
        return a+(b-a)*(10*u**3-15*u**4+6*u**5)
    def check(pp,a,path):
        pp.sync_world()
        world=pp.planner.planning_world
        before=np.vstack([a,path[:-1]])
        guards.validate_contact_escape(world,np.stack([(before+path)/2,path],1).reshape(-1,7),{})
    def connected(cap,pp,pre,end,orientation):
        path,insert=original(cap,pp,pre,end,orientation)
        now=c.arm_state(cap.unwrapped,cap.joint_names)[:7]
        link=bridge(start,path[-1])
        check(pp,now,np.vstack([entry,link]))
        cap.pp=pp
        return entry,np.vstack([link,insert])
    def joint(cap):
        return c.arm_state(cap.unwrapped,cap.joint_names)[:7]
    def persist(cap,job,out):
        pilot.verify_held_exit(cap)
        actual=np.asarray(cap.frames['state'])[86,:7]
        wrist=np.asarray(cap.frames['wrist_mask'][86])
        y,x=np.where(wrist.squeeze()>0)
        if not len(x):raise pilot.Rejected('invisible target')
        offset=float(abs(x.mean()-(wrist.squeeze().shape[1]-1)/2)/wrist.squeeze().shape[1])
        now=joint(cap)
        path=bridge(now,finish)
        check(cap.pp,now,path)
        for q in np.vstack([path,[finish]*10]):
            cap.tick(q,-1.)
            if not cap.events[-1]['held'] or cap.events[-1]['clearance_m']<.017:raise pilot.Rejected('handoff clearance or hold')
        pilot.verify_held_exit(cap)
        endq=joint(cap)
        n=len(cap.events)
        errors=np.rad2deg(abs(np.stack([actual-start,endq-finish]))).max(axis=1)
        info=dict(case=key,actor=job['actor'],start=86,end=n,start_q=actual.tolist(),end_q=endq.tolist(),
                  max_errors_deg=errors.tolist(),offset=offset,clearance=cap.events[-1]['clearance_m'],
                  base=cap.max_base_drift,lift=cap.max_lift_drift)
        (work/'measured.json').write_text(json.dumps(info))
        if not np.all(errors<=.5) or offset>.1:raise pilot.Rejected('pose or centering mismatch')
        cap.phase=4
        cap.tick(finish,-1.)
        if not cap.events[-1]['held']:raise pilot.Rejected('lost at transfer')
        return info
    with patch.object(pilot,'Capture',Capture),patch.object(pilot,'connected_insert',connected),patch.object(pilot,'persist',persist):
        info=pilot.demonstration(env,obs,target,shelf,slot,job,work,use_connected_insert=True,
                                 guarded_sequence=True,body_target=hold.command[8:11])
    return dict(case=key,info=info)

if __name__=='__main__':
    idx=int(sys.argv[1])
    data=json.loads((root/'aligned_stations.json').read_bytes())
    row=data['poses'][idx]
    key=row['case']
    tail=f":0:{row['level']-1}:{row['column']-1}:0"
    actor,=[s for s in json.loads((root/'row_gap3.json').read_bytes())['rows'] if s.endswith(tail)]
    job=dict(id=idx,row=1,seed=881000,actor=actor,sku=key)
    work=Path(sys.argv[2]).resolve()/f'{idx:02d}'
    work.mkdir()
    out=work/'vision'
    assert hashlib.sha256(json.dumps(data['poses'],sort_keys=True).encode()).hexdigest()=='ffb1bf27f5d92c915a87c62d4b2c0f1b94b75dce15d7b0bba4a87f6425df1f4f'
    data['source_shelf']=str(published)
    station=work/'stations.json';station.write_text(json.dumps(data))
    class Scene:
        rear_gap3=True
    import sapien
    gpu=int(sys.argv[3])
    device=f'cuda:{gpu}'
    assert sapien.Device(device).pci_string=={1:'0000:09:00.0',2:'0000:0e:00.0'}[gpu]
    with patch.object(probe,'PREVIEWS',[key]),patch.object(probe,'trial',trial),install('recovery',out):
        probe.run(assets,ref/'recovery_v01/shelf_calibration.json',out,device,selected_case=key,
                  selected_impulse='tip',published_shelf=published,aligned_stations=(station,sha(station)),disturbance=Scene())
    t,=json.loads((out/'full_shelf_visual_readback.json').read_bytes())['trials']
    if 'error' in t: raise RuntimeError(t['error'])
    assert t['info']['case']==key
    (work/'pass.json').write_text(json.dumps(t['info']))
    print(t,flush=True)
