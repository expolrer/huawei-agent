"""Re-evaluate just the archived roll candidate after an LP numerical failure."""
from grape_roll import Path, sys, json, hashlib, observation, archived_scene, compare_pads, evaluate_arm, run

assert sys.argv[1:] in (['--check'],['--run'])
root=Path.cwd()
run(root,True)
raw=(root/'grapeRoll29.UlIMlamh/grape.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='aca6c147b0ff6723840b2d34b1837c87a534a59b4712b3522d23d808f886d3ef'
record=json.loads(raw)
c=record['candidate']
args=observation(root,c['case'],c['index'])
folder,assets,t,fit,x,model=args
assert record['source']==hashlib.sha256((folder.parent/'full_shelf_visual_readback.json').read_bytes()).hexdigest()
assert record['motion_authorized'] is False and c['screen']
_,scene=archived_scene(folder,assets,t['neighbor_audit']['target'])
params=dict(angle=c['angle'],offset=c['offset'],tilt=c['tilt'],setback=c['mm']*.001,roll=c['roll'])
assert list(compare_pads(folder,fit,x,model,obstacles=scene,**params)[-1])==c['gap']
assert compare_pads(folder,fit,x,model,closure=True,**params)==c['pads']
print(compare_pads(folder,fit,x,model,**params),flush=True)
if sys.argv[1]=='--run':
    for key,mode in [('entry',False),('exit','outward_exit')]:
        record[key]=evaluate_arm(*args,fine=True,transfer=True,setback=params['setback'],
            diagnostic_band=(c['angle'],c['offset'],c['tilt']),lift=mode,roll=c['roll'])
        assert not isinstance(record[key],str),record[key]
    with Path(__file__).with_name('grape.json').open('x') as stream:
        json.dump(record,stream,allow_nan=False)
