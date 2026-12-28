"""Development only: full closed loop with deck initialization."""
from pathlib import Path
import hashlib, os, subprocess as sp, sys

root=Path.cwd()
src=root/'orange02.g6eUs9cN'
dst=Path(__file__).resolve().parent
assert __debug__ and dst.parent==root and dst.name.startswith('depthO26.')
assert not any(k.startswith('DEV_') for k in os.environ)
assert hashlib.sha256((src/'orange.sha256').read_bytes()).hexdigest()=='496eb23b4b54e534843366f9cfc4364bb2c02e1d13b016acf29348abf0f7e39d'
sp.run(['sha256sum','--quiet','-c','orange.sha256'],cwd=src,check=True)
assert hashlib.sha256((root/'front400_v2/dev_controls/fixed_route02/results.json').read_bytes()).hexdigest()=='3d7ab616be40fdec1a587188fdbb997d0bdd575c432863444a5695ed699a76d4'
manifest=[]
for line in (src/'orange.sha256').read_text().splitlines():
    _,name=line.split()
    assert Path(name).name==name
    data=(src/name).read_bytes()
    if name=='next_plan.py':
        data=(root/'singleO.nl2a215w/next_plan.py').read_bytes()
        assert hashlib.sha256(data).hexdigest()=='a4453a77e2b1bf914cf62fcc66599be668f53ac84b002d1f997524d126cd4a08'
    if name in ('dev_pair_worker.py','orange_control.py','repair_fresh.py'):
        s=data.decode().replace('orange_contact01','orange_deckref26')
        if name=='dev_pair_worker.py':
            s=s.replace("batch=batch.parent/'orange_deckref26'","batch=root/'orange_deckref26'")
            anchor="        profile['lift_m']=fixed_lift(config['station_refs'],job,err,profile,wide)"
            assert s.count(anchor)==1
            s=s.replace(anchor,"""        # Keep the original commanded station for the changed seat height.
        frozen=config['station_refs'][str(job['id'])]['lifts'][int(wide)]
        assert abs(profile['lift_m']-frozen)<.00001
        (work/'lift_comparison.json').write_text(json.dumps(dict(derived=profile['lift_m'],frozen=frozen)))
        profile['lift_m']=frozen
"""+anchor)
            assert s.count('    settling=StationHold(env)')==1
            s=s.replace('    settling=StationHold(env)',"""    import trimesh
    mesh=trimesh.load(root/'scene/shelf_metal_lateral_gap2.glb',force='scene').to_mesh()
    tops=mesh.triangles[(mesh.face_normals[:,2]>.99)&(mesh.area_faces>.1),:,2]
    surfaces=np.unique(tops)+float(shelf.pose.sp.p[2])
    lane=[products[pilot.row_actor_name(job,n)] for n in (1,2,3)]
    deck=float(surfaces[np.argmin(abs(surfaces-bottom(target)[2]))])
    def support():
        return dict(deck=deck,foot=[bottom(x).tolist() for x in lane],
                    poses=[pilot.transform(x.pose).tolist() for x in lane],
                    asleep=[bool(x._bodies[0].is_sleeping) for x in lane])
    old_support=support()
    assert job['sku']=='OrangeJuicePET' and np.allclose(rot[2],[0,0,1],atol=1e-6)
    for n,obj in enumerate(lane):
        dz=bottom(obj)[2]-deck
        assert abs(dz-.002)<.00005
        refs[n][2]-=dz
        obj.set_pose(sapien.Pose(p=refs[n],q=obj.pose.sp.q))
        assert abs(bottom(obj)[2]-deck)<.000002
    (work/'before_seat.json').write_text(json.dumps(old_support))
    history=[support()]
    settling=StationHold(env)""")
            assert s.count('    for _ in range(60):settling.step()')==1
            s=s.replace('    for _ in range(60):settling.step()',"""    for _ in range(60):
        settling.step()
        history.append(support())
    (work/'support_history.json').write_text(json.dumps(history,allow_nan=False))""")
            assert s.count('            substeps.append(tick)')==1
            s=s.replace('            substeps.append(tick)',"""            tick['gap']=[]
            substeps.append(tick)""")
            s=s.replace("                    tick['pairs'].append", """                    tick['gap'].append(dict(sleep=[bool(getattr(body,'is_sleeping',False)) for body in co.bodies],
                        points=[[float(pt.separation),float(np.linalg.norm(pt.impulse)),pt.position.tolist(),pt.normal.tolist()] for pt in co.points]))
                    tick['pairs'].append""")
            assert "tick['gap'].append" in s
            assert s.count("        actions=generate(root,actions)")==1
            s=s.replace("        actions=generate(root,actions)", """        reference_arm=actions[86:166,:7].copy()
        actions=generate(root,actions)""")
            assert s.count('            if jaw_dev and before_close:')==1
            s=s.replace('            if jaw_dev and before_close:',"""            if orange and before_close:
                if cmd[7]<0:
                    before_close=False
                elif cmd[7]>0 and not held and not attached:
                    cmd=cmd.copy()
                    if step<80:
                        w=min(1.,(80-step)/20.)
                        with (work/'prefix.jsonl').open('a') as stream:
                            print(json.dumps(dict(step=step,policy=cmd.tolist(),reference=reference_arm[step].tolist(),weight=w)),file=stream)
                        cmd[:7]=w*reference_arm[step]+(1-w)*cmd[:7]
                    cmd[7]=config['orange_open']
                    try:
                        cmd[:7]=center_command(fk,np.asarray(cmd[:7],float),torso,center[0],step)
                    except ValueError as exc:
                        raise pilot.Rejected(str(exc)) from exc
            if jaw_dev and before_close:""")
            assert s.count('if milk_dev:\n            assert job')==1
            s=s.replace('if milk_dev:\n            assert job','if orange:\n            depth_dev=True\n        if milk_dev:\n            assert job')
        elif name=='repair_fresh.py':
            assert s.count('str(gpu)')==2
            s=s.replace('str(gpu)',"'1'")
        else:
            s=s.replace("target=base.parent/'orange_deckref26'","target=root/'orange_deckref26'")
            s=s.replace('driver.p=dict(p,run_ids=ids','driver.p=dict(p,orange_open=0.793408989906311,run_ids=ids')
            s=s.replace("fcntl.LOCK_EX|fcntl.LOCK_NB","fcntl.LOCK_EX")
            s=s.replace("        driver.lock=lock","""        driver.lock=lock
        prior_dir=root/'orange_deck26b'
        report=prior_dir/'results.json'
        assert (root/'depthO26.hOdyXlvb/queue.log').read_text().splitlines()[-1]=='finished '+sha(report)
        for cond in ['transfer_nominal','transfer_double']:
            for key in ids:
                folder=prior_dir/cond/'lift8'/format(key,'03')
                assert json.loads((folder/'wake.json').read_bytes())['sleep']
                assert (folder/'substeps.jsonl').is_file()""")
            a=s.index("    for name in ('station.json'")
            b=s.index('    ticks=',a)
            s=s[:a]+"""    # New initial-condition cohort, never pool with the original starts.
    old=root/'orange_support26'/b.relative_to(target)
    assert json.loads((b/'before_seat.json').read_bytes())==json.loads((old/'support_history.json').read_bytes())[0]
    assert sha(b/'station.json')==sha(old/'station.json')
    if (old/'variation.json').exists():
        assert sha(b/'variation.json')==sha(old/'variation.json')
    same=root/'orange_deck26b'/b.relative_to(target)
    for name in ('support_history.json','alignment.json','start.json','station.json'):
        assert sha(same/name)==sha(b/name)
    with np.load(same/'post_step.npz') as x,np.load(b/'post_step.npz') as y:
        np.testing.assert_array_equal(x['after'][:86],y['after'][:86])
    history=json.loads((b/'support_history.json').read_bytes())
    assert len(history)==61
    first=history[0]
    np.testing.assert_allclose(np.array(first['foot'])[:,2],first['deck'],atol=2e-6,rtol=0)
    with np.load(a/'movie.npz') as x,np.load(b/'movie.npz') as y:
        np.testing.assert_array_equal(x['action'][:86],y['action'][:86])
        np.testing.assert_array_equal(x['state'][0],y['state'][0])
        n=len(y['action'])
        assert n>=86
"""+s[b:]
            s=s.replace('    return n\\n','    return 0\\n')
            a=s.index('        with cf.ThreadPoolExecutor')
            b=s.index('        assert all([r',a)
            s=s[:a]+"        result={c:driver.lane(i) for i,c in enumerate(p['conditions'],1)}\n"+s[b:]
        compile(s,name,'exec')
        data=s.encode()
    file=dst/name
    if sys.argv[1]=='--check':
        with file.open('xb') as f:f.write(data)
    assert file.read_bytes()==data
    manifest.append(hashlib.sha256(data).hexdigest()+'  '+name+'\n')
m=dst/'orange.sha256'
if sys.argv[1]=='--check':
    with m.open('x') as f:f.writelines(manifest)
assert m.read_text()==''.join(manifest)
os.environ.update(DEV_MATCHED_BASE='1',DEV_FIXED_STATION='1',DEV_ORANGE_CONTACT='1',
    CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    PYTHONPATH='reference96/runs_96/visibleBandsCherrySodaCan96.NFP68eZl:reference96/recovery_full_shelf.Je35cnRJ',
    XDG_CACHE_HOME=str(root/'cache'),MS_ASSET_DIR=str(root/'reference96/sim_runtime_v01/ms_assets'),
    VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
os.execv(sys.executable,[sys.executable,'-B',str(dst/'orange_control.py'),sys.argv[1],hashlib.sha256(m.read_bytes()).hexdigest()])
