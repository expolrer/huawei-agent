from common import *
from collections import Counter
import random,subprocess
O=P/'shape9_27_1227'
def fixed(name,obj):
 p=D/name
 if p.exists():assert read(p)==obj
 else:put(p,obj)
def setup():
 old=read(O/'base_data.json')
 selected=[]
 rng=random.Random(9273020)
 for k in SEEN:
  for scale in (1,2):
   a=[r for r in old if r['sku']==k and r['scale']==scale]
   assert len(a)==25
   selected.extend(rng.sample(a,15))
 assert len({r['seed'] for r in selected})==270
 fixed('base_data.json',selected)
 protocol=read(O/'protocol_v3.json')
 protocol['code']={f:sha(D/f) for f in protocol['code'] if (D/f).is_file()}
 protocol['training']['base'].update(samples=270)
 protocol['training']['tune'].update(samples=540)
 protocol['adaptation']='First 9 x 30, train from scratch. Then load frozen base snapshot and train on 27 x 20 independent demos. No replay. Previous evaluation groups excluded.'
 protocol['selection_seed']=9273020
 protocol['evaluation']='Paired 202612270 and 202612271 tests, trained weights locked before deployment.'
 fixed('protocol_v3.json',protocol)
 print("PLAN_OK",len(selected),flush=True)
def waitram(m):
 while int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])<m*1024**2:
  pause();time.sleep(9)
def fit(stage):
 pause()
 assert guard()['scene']==scene
 des=read(D/'protocol_v3.json')
 out=D/stage
 if not (out/'finished.json').exists():
  waitram(7)
  with dev13.lease.lease('dex3020_'+stage,16500 if stage=='tune' else 11300) as (gpu,start):
   proc=subprocess.Popen([sys.executable,'-Bu','train3.py',stage],cwd=D,env=dev13.lease.env(),pass_fds=(gpu.fileno(),))
   while proc.poll() is None and not (out/'epoch001.json').exists():time.sleep(2)
   dev13.lease.ready(start)
   assert proc.wait()==0
 stamp=read(out/'finished.json')
 assert stamp['weights']==sha(out/'final.pt') and stamp['epoch']==des['training'][stage]['epochs']
 print("FINISHED",stage,stamp['weights'],time.ctime(),flush=True)
def collect():
 from verify2 import inspect_run,launch
 old=read(O/'tune_data.json')
 assert Counter((r['sku'],r['scale']) for r in old)==Counter({(k,j):5 for k in UNSEEN for j in (1,2)})
 adj={r['sku']:r['adj'] for r in old}
 needs=Counter({(k,j):5 for k in UNSEEN for j in (1,2)})
 good=[];bad=[]
 for rnd in range(10):
  pool=list(needs.elements());random.Random(2300+rnd).shuffle(pool)
  rows=[]
  for i in range(((len(pool)+17)//18)*18):
   k,v=pool[i%len(pool)]
   uid=960000+rnd*1000+i
   rows.append(dict(id=uid,sku=k,scale=v,seed=2027200000+uid,adj=adj[k],split='novel20',variant=100+rnd))
  tag='top%02d'%rnd
  job=dict(scene=scene,tag=tag,file=str(D/'expert.py'),sha=sha(D/'expert.py'),groups=[rows[i:i+18] for i in range(0,len(rows),18)],finish=True)
  fixed(tag+'.json',job)
  d=D/tag
  if not (d/('done_'+tag+'.json')).exists():
   waitram(17)
   with guarded() as locks:launch(d,job,locks)
  fresh,failed=inspect_run(d,job);bad+=failed
  for r in fresh:
   key=(r['sku'],r['scale'])
   if needs[key]:good.append(r);needs[key]-=1
  put(D/'qc.json',dict(good=len(good),miss=list(needs.elements()),rejected=bad))
  if sum(needs.values())==0:break
 assert len(good)==270
 full=old+good
 assert Counter(r['sku'] for r in full)==Counter({k:20 for k in UNSEEN})
 allrows=full+read(D/'base_data.json')
 assert len({r['seed'] for r in allrows})==len({(r['origin'],r['env']) for r in allrows})==810
 fixed('tune_data.json',full)
 print('COLLECTION_OK',len(full),len(bad),flush=True)
if __name__=='__main__':
 with (D/(sys.argv[1]+'.lock')).open('a') as l:
  fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if sys.argv[1]=='plan':setup()
  elif sys.argv[1]=='base':fit('base')
  elif sys.argv[1]=='collect':
   collect()
   while not (D/'base/finished.json').exists():pause();time.sleep(5)
   fit('tune')
  elif sys.argv[1]=='tune':fit('tune')
