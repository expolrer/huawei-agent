"""Fresh precommitted train/val/test split. Never train on a partial gate."""
import fcntl
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import wide04 as wide
from wide04 import read, publish, sha, stage

root = wide.root
out = Path('corpus05')
file = 'pick_corpus05.py'
collector = '3e82fc7f2c03715580572e30a034980429902297a287aab35b73009f0d98670d'
pins = {
    file: collector,
    'wide04.py': '850712664eb9448994ff39bf7a57a5d59e648c8739348c313b371beb5c6cf30b',
    'wide04/plan.json': 'bb953b131e5ce1bbc0bd155fe4573397315f37173f0cbfa2ff09feef0fb10392',
    'run.sh': 'a57dab00e220ad4f5710251cd4ae7499307cf5dc1a6e8a41f24e5b350a500e6e',
    'sim88.py': 'd91f27804ce6cb6ac739dbd3eebd31abff7bc9c876d258be8068135be25fe1bd',
    'entry.py': 'e7f5c564abc485274c1ab867f909f5d2cc7f28b720cc92f51f0534da9c8575b3',
    'main88.py': '666897d84274e103d9bbd0b6e83d0fbf6e7704dedeb69f0d4d4fc0c5f27c3d54',
    'camera.py': '73aa2546c85648ebfb147e147dbdf783878a956d63f1f432dd3ebda7ab06a603',
    '../path96.py': '9c43dbf66a1bbb535c6334cfc12e940c4f50af6c00b3bc4a2de48059ce4df9e6',
    '../checks/r88a/passed.json': '72ed0b3a385f215e810ec802431d2669abe0f61455634e652b38c3e97ef651a2',
    '../work/out/station_r88a/stations.json': '1ddea393e76e26946b55ccba039a4f31d6dabe6323970c11a21f49134ae1a6be',
    '../work/portable/yam108/manifest.json': 'de563745d58836320428db6dbd058f90ab02ab6dc16f4863ce5712d663919b6e',
}


def guard():
    wide.guard()
    assert all(sha(k) == v for k,v in pins.items())
    for w in ('d04_0', 'd04_1', 'c05_0', 'c05_1', 'r05_0', 'r05_1'):
        assert not (Path(w)/'stop').exists()
    assert not (out/'PAUSE').exists()


def dataset():
    guard()
    adj = read('offsets.json')
    adj['33'].update(wide.settings[33])
    groups = []
    # Groups stay in a single split. Each of the initial five batches is replayed
    # in a fresh process at its original replica slot and with the same prefix.
    for g in range(50):
        split = 'train' if g < 40 else 'val' if g < 45 else 'test'
        group = []
        for j in range(8):
            i = 3600 + 8*g + j
            k = i % 36
            group.append(dict(id=i, sku=k, scale=1+((i//36+k)%2), seed=2026150000+i,
                              adj=adj.get(str(k),{}), variant=k, split=split))
        groups.append(group)
    samples = [r for group in groups for r in group]
    assert len({r['seed'] for r in samples}) == 400
    for split, size in [('train',320),('val',40),('test',40)]:
        counts = Counter(r['sku'] for r in samples if r['split']==split)
        assert len(counts)==36 and sum(counts.values())==size and max(counts.values())-min(counts.values())<=1
    prior = set()
    for p in root.glob('*/done_*.json'):
        if p.parent.name.startswith(('c05_', 'r05_')):
            continue
        if p.name=='done_warm.json' and read(p)['tag']=='warm':
            continue
        prior.update(r['seed'] for group in read(p)['groups'] for r in group)
    assert not prior.intersection(r['seed'] for r in samples)
    return groups


def jobs(groups, replay):
    tag = 'replay05' if replay else 'corpus05'
    tasks = []
    for i in (0,1):
        selected = groups[i:5 if replay else 50:2]
        task = dict(groups=selected, file=file, sha=collector, scene=stage, tag=tag, finish=True)
        if replay:
            sources=[]
            for j in range(len(selected)):
                d=Path(f'c05_{i}/corpus05_{j:03d}')
                h=sha(d/'motion.npz')
                assert h==read(d/'results.json')['sha']
                sources.append(dict(folder=str(d),sha=h))
            task['sources']=sources
        tasks.append(task)
    return tasks


def run_pair(tasks, prefix):
    assert not list(root.glob('*/job.json'))
    for i in (0,1):
        with open(f'collector_{i}.lock','a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not Path(f'{prefix}_{i}').exists()
    children=[]
    for i,job in enumerate(tasks):
        guard()
        w=Path(f'{prefix}_{i}')
        proc=subprocess.Popen(['bash','run.sh',str(i),'8',str(w),('13300','8000')[i]])
        children.append(proc)
        for t in range(140):
            assert proc.poll() is None, (w,proc.returncode)
            if (w/'kit.log').exists() and 'PICK_READY' in (w/'kit.log').read_text(errors='ignore'):
                break
            time.sleep(3)
        else:
            raise TimeoutError(w)
        guard()
        pose=read(w/'pose1.json')
        assert (pose['card'],pose['N'],pose['stage'])==(1,8,stage)
        assert int((w/'pid').read_text())==proc.pid
        publish(w/'job.json',job)
        print('DISPATCH',w,proc.pid,len(job['groups']),flush=True)
    codes=[p.wait() for p in children]
    assert codes==[0,0], codes


def verify(path,job,group):
 assert shutil.disk_usage(root).free>30*2**30
 folder=path.parent
 doc=read(path)
 assert doc['stage']==stage==job['scene'] and doc['stream'] and doc['collector']==job['sha']==sha(root/job['file'])
 assert doc['physics_hz']==240 and doc['control_hz']==20 and doc['sha']==sha(folder/'motion.npz')
 assert job['tag']==doc['tag'] and job['file']==file and doc['tag'] in ('corpus05','replay05')
 assert len(group)==len(doc['rows'])==8
 init=read(folder/'initial.json')
 with np.load(folder/'motion.npz',allow_pickle=False) as data:
  s={k:data[k] for k in data.files}
 t=len(s['labels'])
 assert s['obs'].shape==(t,8,4,144,192) and s['obs'].dtype==np.uint16
 assert np.array_equal(s['frame_index'],np.arange(t))
 assert s['obs'][:,:,1::2].max()==1
 ok=[]
 for e,j in enumerate(group):
  trial=doc['rows'][e]
  assert all(j[k]==trial[k] for k in j)
  k=j['sku'];n=trial['frames'];assert n==s['count'][e] and j['seed']==s['seed'][e] and k==s['sku'][e] and j['scale']==s['scale'][e]
  assert j['id']%36==k and j['seed']==2026150000+j['id']
  assert not j.get('padding') and 3600<=j['id']<4000
  nm='s%d_%03d'%(j['scale'],j['id'])
  result=dict(key=nm,variant=j['variant'],sku=k,seed=j['seed'],scale=j['scale'],id=j['id'],count=n,source=str(folder),ok=False,
     phase=trial['phase'],reason=trial['reason'])
  ok.append(result)
  result.update(peak_N=trial['force'][1],end_tilt=trial['tilt_deg'][-1])
  lab=s['labels'][:n]
  carry=np.isin(lab,['lift','extract','clear','handoff','hold'])
  grip=s['both'][:n,e]>=6
  def first(mask):
   frames=np.flatnonzero(mask)
   return int(frames[0]) if len(frames) else None
  result.update(first_grip=first(grip),first_loss=first(carry & ~grip),
                first_clear=first(carry & grip & (s['clearance'][:n,e]>=.017)),
                first_tracking_error=first(np.max(abs(s['action'][:n,e,:7]-s['post'][:n,e,:7]),axis=1)>np.deg2rad(.5)),
                first_low=first(np.isin(lab,['extract','clear','handoff','hold']) & (s['delta'][:n,e]<.009)),
                events=trial['events'],sha=doc['sha'])
  if not trial['ok']:continue
  p=init[e];assert n==t and p['sku']==k and not trial['events']
  x={key:v[:,e] for key,v in s.items() if key not in ('labels','count','goal','start_stock','offsets','frame_index','seed','scale','sku')}
  obs=x['obs'];mask=obs[:,1::2];depth=obs[:,::2]
  assert all(np.isfinite(a).all() for a in x.values())
  assert np.array_equal(x['state'][1:],x['post'][:-1])
  assert max(p['mount_mm'],p['link_mm'],p['base_mm'],p['lift_mm'])<1 and p['angle_deg']<.5 and p['q_rad']<np.deg2rad(.5)
  assert x['force'].max()<=50 and x['other_disp'].max()<=.003 and x['other_deg'].max()<=1
  assert np.linalg.norm(x['cart'],axis=1).max()<=.005
  assert abs(x['lift']-x['lift'][0]).max()<.002
  assert np.abs(np.diff(x['action'][:,:7],axis=0)).max()*20<=.901
  assert np.abs(np.diff(x['action'][:,:7],n=2,axis=0)).max()*400<=2.51
  carry=np.flatnonzero(s['labels']=='lift')[0]
  assert ((x['contact'][carry:]==3).sum(1)>=6).all()
  assert x['clearance'][-6:].min()>=.017 and np.all(s['labels'][-6:]=='hold')
  assert x['tilt_deg'][-6:].max()<=8 and x['wrist_deg'][-6:].max()<=5
  assert abs(x['post'][-6:,:7]-s['goal']).max()<=np.deg2rad(.5)
  pixels=((mask>0)&(depth>0)).sum(axis=(2,3))
  if np.any(x['delta'][np.isin(s['labels'],['extract','clear','handoff','hold'])]<.009):
   result.update(reason='lift9mm',phase='qa')
   continue
  if not (pixels[0,0]>=32 and pixels[:,1].max()>0 and pixels[-6:].min()>0):
   result.update(reason='invalid_depth_or_mask',phase='qa')
   continue
  result.update(ok=True,sha=doc['sha'],clear_mm=x['clearance'][-6:].min().item()*1000,
                tilt6=x['tilt_deg'][-6:].max().item(),wrist6=x['wrist_deg'][-6:].max().item())
 return ok


def audit(tasks, prefix):
    rows=[]
    exact=[]
    for i,task in enumerate(tasks):
        w=Path(f'{prefix}_{i}')
        tag=task['tag']
        assert task==read(w/f'done_{tag}.json')
        for j,group in enumerate(task['groups']):
            d=w/f'{tag}_{j:03d}'
            result=verify(d/'results.json',task,group)
            assert len(result)==8
            for row,trial in zip(result,group):
                row['split']=trial['split']
            rows.extend(result)
            if tag=='replay05':
                source=task['sources'][j]
                ref=Path(source['folder'])/'motion.npz'
                assert source['sha']==sha(ref)
                with np.load(ref,allow_pickle=False) as x,np.load(d/'motion.npz',allow_pickle=False) as y:
                    assert set(x.files)==set(y.files)
                    differences=[k for k in x.files if not np.array_equal(x[k],y[k])]
                exact.append(dict(source=source,replay=str(d),sha=sha(d/'motion.npz'),different=differences))
    publish(out/(prefix+'_attempts.json'),rows)
    if exact:
        publish(out/'exact.json',exact)
    n=40 if exact else 400
    assert len(rows)==len({r['seed'] for r in rows})==n
    print('QA',prefix,len(rows),Counter(r['reason'] for r in rows),flush=True)
    return all(r['ok'] for r in rows) and all(not item['different'] for item in exact)


def main():
    guard()
    with open('corpus05.lock','a') as lock,open('plan.lock','a') as plan,open('audit.lock','a') as audit_lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        print('WAIT_WIDE04',flush=True)
        fcntl.flock(plan,fcntl.LOCK_EX)
        fcntl.flock(audit_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        assert 'WIDE_FINISHED' in Path('wide04.log').read_text()
        for i in (0,1):
            assert read(f'd04_{i}/done_wide04.json')==wide.plan(i)
        rows=read('wide04/attempts.json')
        assert len(rows)==360 and all(r['ok'] for r in rows)
        assert sorted((r['scale'],r['id']) for r in rows)==[(s,k) for s in (1,2) for k in range(180)]
        groups=dataset()
        tasks=jobs(groups,False)
        out.mkdir()
        publish(out/'plan.json',dict(jobs=tasks,replay_groups=list(range(5)),pins=pins,
                                     sha=sha(__file__),wide=sha('wide04/attempts.json')))
        run_pair(tasks,'c05')
        if not audit(tasks,'c05'):
            print('BLOCKED_COLLECTION',flush=True)
            return
        replay=jobs(groups,True)
        publish(out/'replay.json',replay)
        run_pair(replay,'r05')
        match=audit(replay,'r05')
        publish(out/'review.json',dict(exact=match,training_authorized=False,
            hashes={k:sha(out/k) for k in ('plan.json','replay.json','c05_attempts.json','r05_attempts.json','exact.json')}))
        print('REVIEW',match,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--launch']:
        main()
    else:
        print('PLAN',len(dataset()))
