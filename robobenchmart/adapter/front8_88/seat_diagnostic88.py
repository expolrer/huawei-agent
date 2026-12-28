"""Isolated black-coffee control: same XY and motion, remove initial free fall only."""
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def instrument(raw):
    assert hashlib.sha256(raw).hexdigest() == '4cc5442af136d3e60845a5ff4386ba5c523f5e67a960e4b4d18c9b30528450bc'
    src = raw.decode()
    marker = '    settling=StationHold(env)'
    assert src.count(marker) == 1
    src = src.replace(marker, """    assert job['sku']=='BlackCoffeeCan' and int(job['level'])==3
    import trimesh
    mesh=trimesh.load(root/'scene/shelf_metal_lateral_gap2.glb',force='scene').to_mesh()
    tops=mesh.triangles[(mesh.face_normals[:,2]>.99)&(mesh.area_faces>.1),:,2]
    assert np.allclose(rot[2],[0,0,1],atol=1e-6)
    surfaces=np.unique(tops)+float(shelf.pose.sp.p[2])
    lane=[products[pilot.row_actor_name(job,i)] for i in (1,2,3)]
    z0=np.array([bottom(obj)[2] for obj in lane])
    deck=surfaces[np.argmin(abs(surfaces-z0[0]))]
    assert np.allclose(z0-deck,.002,rtol=0,atol=.00005)
    for n,obj in enumerate(lane):
        pose=obj.pose.sp
        refs[n][2]-=z0[n]-deck
        obj.set_pose(sapien.Pose(p=refs[n],q=pose.q))
        assert abs(bottom(obj)[2]-deck)<2e-6
    def report(stage):
        xyz=[pilot.cloud(obj) for obj in lane]
        tilt=[float(np.degrees(np.arccos(np.clip(pilot.transform(obj.pose)[2,2],-1,1)))) for obj in lane]
        bounds=[v@rot[:,1] for v in xyz]
        print('SEAT',stage,'tilt_deg',tilt,'bottom_mm',[float(1000*(v[:,2].min()-deck)) for v in xyz],
              'depth_gap_mm',[float(1000*(b.min()-a.max())) for a,b in zip(bounds,bounds[1:])],flush=True)
    report('initial')
""" + marker)
    for fn in ('settling','hold'):
        key=f'    for _ in range(60):{fn}.step()'
        assert src.count(key)==1
        src=src.replace(key,f'''    for tick in range(60):
        {fn}.step()
        if tick in (0,4,19,59):report(('{fn}',tick+1))''')
    return compile(src,'seat_diagnostic88','exec')


if __name__=='__main__':
    eid=int(sys.argv[1])
    gpu={254:'2',259:'1',287:'1'}[eid]
    root=Path(__file__).resolve().parent.parent
    os.chdir(root)
    source=root/'code.oKehsEpM/demo88.py'
    script=instrument(source.read_bytes())
    locks=[open(name,'r') for name in ('front400_v1/queue.lock','collect.lock')]
    for lock in locks:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader']).strip()
    data=Path('planned.csv').read_bytes()
    assert hashlib.sha256(data).hexdigest()=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    p=root/f'seat_probe01_{eid}'
    p.mkdir()
    (p/'accepted').mkdir()
    (p/'planned.csv').write_bytes(data)
    os.environ['TMPDIR']=tempfile.tempdir=str(p)
    sys.path.insert(0,str(source.parent))
    sys.argv=[str(source),str(eid),str(p),gpu,'accepted']
    exec(script,dict(__file__=str(source),__name__='__main__'))
