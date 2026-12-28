import json,sys,hashlib,os,pathlib,time
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
adj=json.loads(Path('offsets.json').read_bytes())
def jobs(k):
 return [dict(sku=i%36,id=i,seed=2026150000+i,scale=k,adj=adj.get(str(i%36),{})) for j in range(5) for i in [36*j+(b+32)%36 for b in range(36)]]
a,b=jobs(1),jobs(2)
gs=[[s[k:k+8] for k in range(0,176,8)] for s in (a,b)]
gs[0].append(a[176:]+b[176:])
assert all(len(g)==8 for groups in gs for g in groups)
assert sorted((j['scale'],j['id']) for groups in gs for g in groups for j in g)==[(k,i) for k in [1,2] for i in range(180)]
tag='paired01'
file=Path('pick.py')
compile(file.read_text(),str(file),'exec')
sha=hashlib.sha256(file.read_bytes()).hexdigest()
for i in [int(k) for k in sys.argv[1:]]:
 w=Path('w%d'%i)
 assert (w/'pid').exists() and 'PICK_READY' in (w/'kit.log').read_text(errors='ignore')
 assert not (w/'job.json').exists() and not (w/('done_'+tag+'.json')).exists()
 q=dict(tag=tag,file=str(file),sha=sha,groups=gs[i],finish=False,start=time.time(),split='transfer_dev',scene='6b12e864d1b76528bfc19370d42c578031865af4e1f50ea9af1906ef8682dfc9')
 (w/'temp.json').write_text(json.dumps(q,indent=1))
 (w/'temp.json').rename(w/'job.json')
 print('dispatched',w,len(q['groups'])*8,sha)
