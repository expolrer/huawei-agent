"""Stage an isolated uniform-reset variant of the pinned GPU1 development queue."""
import hashlib
import os
from pathlib import Path
import subprocess as sp
import sys

root = Path.cwd()
src = root/'route03.PMKFMhp2'
dst = Path(__file__).resolve().parent
assert __debug__ and dst.parent == root and dst.name.startswith('uniform04.')
assert not any(k.startswith('DEV_') for k in os.environ)
assert sys.argv[1:] in (['--check'], ['--run'], ['--resume'])
stage = sys.argv[1] == '--check'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def once(s, before, after):
    assert s.count(before) == 1, before
    return s.replace(before, after)


def worker(s):
    assert s.count('fixed_route03') == 2
    s = s.replace('fixed_route03', 'uniform_route04')
    s = once(s, '        start,finish=old', """        demo_states=old['state'].copy()
        demo_commands=old['action'].copy()
        idle=demo_states[0,:8]
        start,finish=old""")
    s = once(s, '    lock=dataset_reset(env,profile)', """    archive=np.r_[profile['measured_arm_rad'],profile['measured_jaw_m']]
    profile.update(measured_arm_rad=idle[:7].tolist(),measured_jaw_m=float(idle[7]))
    lock=dataset_reset(env,profile)""")
    s = once(s, '        origin,mount=measure()', '        mount=np.linalg.solve(origin,pilot.transform(b.agent.torso_lift_link.pose))')
    s = once(s, '    with Capture(env,obs,target,shelf,slot,body_target=hold.command[8:11]) as cap:', """    from uniform_record04 import Recorder
    origin,mount=measure()
    rec=Recorder(work,b.agent,hold,pilot.transform,target,origin,archive,actions,variation,err,demo_commands,demo_states,root)
    attached=False
    step=-1
    source='preparation'
    with Capture(env,obs,target,shelf,slot,body_target=hold.command[8:11]) as cap:""")
    s = once(s, '                    audit_poses.append(snapshot())', """                    audit_poses.append(snapshot())
                raw_command=raw if source in ('policy','lift','terminal') else np.r_[q,g]
                rec.tick(self,q,g,attached,source,raw_command,step)""")
    s = once(s, '            super().__exit__(*args)', """            super().__exit__(*args)
            rec.finish(args[1])""")
    s = once(s, '            cap.tick(q,jaw)', """            source='terminal' if terminal_start is not None else 'lift' if step<lift_end else 'policy'
            cap.tick(q,jaw)""")
    s = once(s, '                        cap.tick(q,float(cmd[7]))', """                        source='dwell'
                        cap.tick(q,float(cmd[7]))""")
    s = once(s, '                attached=True', """                assert world.is_object_attached(name)
                attached=True""")
    return once(s, '    gpu=int(sys.argv[3])', """    gpu=int(sys.argv[3])
    assert gpu==1 and sha(Path(__file__).with_name('uniform_record04.py'))==config['recorder']""")


def lane(s):
    s = once(s, "            from duff_control import compare\n            r['identical_steps']", "            from duff_control import compare\n            r['uniform_evidence']")
    s = once(s, '    dest.mkdir()', '    dest.mkdir(exist_ok=True)')
    s = once(s, "        (dest/name).mkdir()", "        (dest/name).mkdir(exist_ok=True)")
    s = once(s, "    shutil.copyfile(src/c/'lift.npy',dest/'lift.npy')\n    np.save(dest/'retreat.npy',retreat_profile())", """    if not (dest/'lift.npy').exists():
        with (dest/'lift.npy').open('xb') as stream:
            stream.write((src/c/'lift.npy').read_bytes())
    assert sha(dest/'lift.npy')==p['lift']
    if not (dest/'retreat.npy').exists():
        with (dest/'retreat.npy').open('xb') as stream:
            np.save(stream,retreat_profile())
    np.testing.assert_array_equal(np.load(dest/'retreat.npy'),retreat_profile())""")
    s = once(s, '        if imported and i<3:', """        assert not (out/'pause_after_trial').exists() and shutil.disk_usage(root).free>55*2**30
        if (folder/'result.json').is_file():
            assert not folder.is_symlink() and (dest/f'{i:03}.log').is_file()
        elif imported and i<3:""")
    return once(s, '        if fixed_station:\n            from paired_station import verify_readback', """        if fixed_station and (r['handoff'] or (folder/'start.json').exists()):
            from paired_station import verify_readback""")


assert sha((src/'duff.sha256').read_bytes()) == '5501f53a5a5d36b776eb1ff5d6e826276d5c43985e1ef8f74cd6128f6d1b9382'
sp.run(['sha256sum','--quiet','-c','duff.sha256'],cwd=src,check=True)
manifest = []
for line in (src/'duff.sha256').read_text().splitlines():
    _, name = line.split()
    assert Path(name).name == name
    data = (src/name).read_bytes()
    if name == 'duff_control.py':
        data = (dst/'uniform_driver04.py').read_bytes()
    if name in ('dev_pair_worker.py','repair_fresh.py'):
        data = (worker if name=='dev_pair_worker.py' else lane)(data.decode()).encode()
    if name.endswith('.py'):
        compile(data, name, 'exec')
    if stage:
        with (dst/name).open('xb') as stream:
            stream.write(data)
    assert (dst/name).read_bytes() == data
    manifest.append(sha(data)+'  '+name+'\n')
for name in ('uniform_record04.py','uniform_route04.py','uniform_driver04.py'):
    data = (dst/name).read_bytes()
    compile(data, name, 'exec')
    manifest.append(sha(data)+'  '+name+'\n')
m = dst/'uniform.sha256'
if stage:
    with m.open('x') as stream:
        stream.writelines(manifest)
assert m.read_text() == ''.join(manifest)
os.environ.update(DEV_MATCHED_BASE='1',DEV_FIXED_STATION='1',DEV_DUFF_ORIGIN='1',DEV_MATCHED_ROUTE='1',
    CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    PYTHONPATH='reference96/runs_96/visibleBandsCherrySodaCan96.NFP68eZl:reference96/recovery_full_shelf.Je35cnRJ',
    XDG_CACHE_HOME=str(root/'cache'),MS_ASSET_DIR=str(root/'reference96/sim_runtime_v01/ms_assets'),
    VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
os.execv(sys.executable,[sys.executable,'-B',str(dst/'duff_control.py'),sys.argv[1],sha(m.read_bytes())])
