from pathlib import Path
import hashlib,json,sys
name,seed,mode,source,ids=sys.argv[1:6]
read=lambda p:json.loads(Path(p).read_bytes())
hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in list(Path('.').glob('*.py'))+[Path(x) for x in ['palm.npy','finger29.npz','scene.json']] if f.name in ('solve10.py','helpers.py','ground.py','flank.py','wrist32.py','skill_path96.py','reverse_wrist30.py','recovery.py','radial_pose.py','palm.npy','finger29.npz','scene.json')}
assert len(hashes)==12
idx=list(map(int,ids.split(','))) if ids!='all' else [v for k in (33,34,35,31,15,2,9,8,30,32,28,19,0,1,5,6,26,3,4,7,10,11,12,13,14,16,17,18,20,21,22,23,24,25,27,29) for v in (k,k+36)]
assert len(set(idx))==len(idx) and all(0<=v<72 for v in idx)
plan=dict(scene=read('scene.json')['version'],seed=int(seed),mode=mode,code=hashes,recipe=read(source+'.json'),rows=[dict(idx=i,sku=i%36)for i in idx])
p=Path('../'+name+'.json')
if p.exists():assert read(p)==plan
else:p.write_text(json.dumps(plan,allow_nan=False))
print(name,len(idx),hashlib.sha256(p.read_bytes()).hexdigest()[:16])