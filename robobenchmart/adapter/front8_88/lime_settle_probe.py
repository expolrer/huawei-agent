"""Observe settling; only --deck --replay allows the frozen liftD motion."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
root=here.parent
src=root/'code.gFIAMjOb/lift36.py'
raw=src.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='344140cd2cb4c7228582624fa5e34a58d96c31f8bd850733d30797f49530b6cb'
code=raw.decode()
marker='    settling=StationHold(env)'
assert code.count(marker)==1
code=code.replace(marker,'''    assert key=="SparklingLime" and idx==3 and len(products)==108
    lane=[products[pilot.row_actor_name(job,i)] for i in (1,2,3)]
    names=[a._objs[0].name for a in lane]
    axis=pilot.transform(shelf.pose)[:3,1]
    def report(stage,tick):
        v=[pilot.cloud(a) for a in lane]
        depth=[x@axis for x in v]
        hits=[]
        for co in env.unwrapped.scene.get_contacts():
            pair=[getattr(b,"entity",b).name for b in co.bodies]
            if set(pair)<=set(names):
                hits.extend([pair,float(p.separation)*1000,float(np.linalg.norm(p.impulse))] for p in co.points)
        row=dict(stage=stage,tick=tick,contacts=hits,names=names,
                 bottom_z_mm=[float(x[:,2].min()*1000) for x in v],
                 gap_mm=[float((b.min()-a.max())*1000) for a,b in zip(depth,depth[1:])],
                 tilt_deg=[float(np.degrees(np.arccos(np.clip(pilot.transform(a.pose)[2,2],-1,1)))) for a in lane])
        with (work/'settle.jsonl').open('a') as log:
            print(json.dumps(row,allow_nan=False),file=log)
    report('initial',0)
'''+marker)
for stage in ('settling','hold'):
    marker=f'    for _ in range(60):{stage}.step()'
    assert code.count(marker)==1
    code=code.replace(marker,f'''    for tick in range(60):
        {stage}.step()
        report("{stage}",tick+1)''')
assert code.count('    class Capture(')==1
replay='--replay' in sys.argv
if replay:
    sys.argv.remove('--replay')
    assert '--deck' in sys.argv
    for file,digest in {
        'liftD/00/start.json':'f7d1b95cbaaf9e34db3b76fcc7c437bc34bc12af134e101419725e04b8ed4d5a',
        'liftD/00/movie.npz':'f020c8d756610ef9cfb83e1bd716da76ac1554db183af38e27ec6f7d7d9902b6',
        'liftD/03/station.json':'b1f8af2007c83c1b1dfe4340c977eeed26aa3f11a6bf13f2da14af705519e6cc',
        'code.gFIAMjOb/lift_path.py':'a0d67038a2a467568a8c0f7c8cbea1316054e222d0d1aba1334d1e7ace555654',
        'limeDeck.ocuMpDXr/03/settle.jsonl':'0db920dc8f1df130ceba8b774bdf463017cb74da799a8cc5dde11b757b2d4f35',
    }.items():
        assert hashlib.sha256((root/file).read_bytes()).hexdigest()==digest,file
    code=code.replace("work.parent/'00/start.json'","root/'liftD/00/start.json'")
    code=code.replace('    class Capture(','''    assert (work/'station.json').read_bytes()==(root/'liftD/03/station.json').read_bytes()
    assert (work/'settle.jsonl').read_bytes()==(root/'limeDeck.ocuMpDXr/03/settle.jsonl').read_bytes()
    with np.load(root/'liftD/00/movie.npz') as original:
        np.testing.assert_array_equal(actions,original['action'])
    class Capture(''')
else:
    code=code[:code.index('    class Capture(')]+'''    assert (work/'station.json').read_bytes()==(root/'liftD/03/station.json').read_bytes()
    return dict(case=key,info=dict(case=key,diagnostic_only=True,commands=0))

'''+code[code.index("if __name__=='__main__':"):]
    code=code.replace("work/'pass.json'","work/'diagnostic.json'")
script=compile(code,str(src),'exec')
if '--deck' in sys.argv:
    sys.argv.remove('--deck')
    prior=root/'limeAudit.Dm9dKD4q/03/settle.jsonl'
    assert hashlib.sha256(prior.read_bytes()).hexdigest()=='9b83437f1738fc624fd9c83632b4a066a39f6bff26a155bd1a3613675e49bbb6'
    correction,=[s for s in prior.parents[1].joinpath('retry.log').read_text().splitlines()
                  if s.startswith('foot correction [')]
    code=code.replace("    report('initial',0)",'''    import trimesh
    mesh=trimesh.load(root/'scene/shelf_metal_lateral_gap2.glb',force='scene').to_mesh()
    tops=mesh.triangles[(mesh.face_normals[:,2]>.99)&(mesh.area_faces>.1),:,2]
    surfaces=np.unique(tops)+float(shelf.pose.sp.p[2])
    heights=np.array([bottom(obj)[2] for obj in lane])
    deck=surfaces[np.argmin(abs(surfaces-heights[0]))]
    np.testing.assert_allclose(heights-deck,.002,atol=.00005,rtol=0)
    for obj,z in zip(lane,heights):
        pose=obj.pose.sp
        obj.set_pose(sapien.Pose(p=pose.p+[0,0,deck-z],q=pose.q))
        assert abs(bottom(obj)[2]-deck)<2e-6
    report('initial',0)''')
    original="    correction=foot0-np.array(data['poses'][idx]['target_world_m'])+[0,0,.060]"
    assert code.count(original)==1
    code=code.replace(original,"    correction=np.fromstring("+repr(correction.split('[')[1].split(']')[0])+",sep=' ')")
    code=code.replace("    lock=dataset_reset(env,profile)",'''    original_station=json.loads((root/'liftD/03/station.json').read_bytes())
    assert abs(profile['lift_m']-original_station['lock']['lift_reference_m'])<1e-8
    profile['lift_m']=original_station['lock']['lift_reference_m']
    lock=dataset_reset(env,profile)''')
    script=compile(code,str(src),'exec')
if sys.argv[1:]==['--check']:
    if replay:
        assert "work/'pass.json'" in code and 'pilot.verify_held_exit(cap)' in code
        assert "work.parent/'00/start.json'" not in code
        assert code.index("assert_array_equal(actions,original")<code.index('    class Capture(')
    print('compiled',src)
    sys.exit()
assert sys.argv[1:]==['--run'] and not (here/'03').exists()
lock=(root/'collect.lock').open('a')
end=time.monotonic()+7200
while True:
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        break
    except BlockingIOError:
        if time.monotonic()>=end:
            raise TimeoutError('collect.lock')
        time.sleep(10)
assert not subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader']).strip()
os.chdir(root)
os.environ['TMPDIR']=str(here)
sys.path.insert(0,str(src.parent))
sys.argv=[str(src),'3',str(here),'1']
exec(script,dict(__file__=str(src),__name__='__main__'))
