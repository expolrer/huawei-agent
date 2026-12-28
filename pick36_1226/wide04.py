"""Paired development only. Use high handoff on all 36 products at the exact paired01 development starts."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

root = Path(__file__).resolve().parent
os.chdir(root)
out = Path("wide04")
stage = "6b12e864d1b76528bfc19370d42c578031865af4e1f50ea9af1906ef8682dfc9"
collector = "9b5c1d3668c60fc90bdac09b2d8fa66f24e1fd9c5d1c5abff8355986e41f08e9"
settings = {33: dict(z=.249, y=.009)}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def publish(p, value):
    tmp = p.with_suffix(".partial")
    with tmp.open("x") as f:
        json.dump(value, f, allow_nan=False, indent=1)
    assert not p.exists()
    tmp.rename(p)


def guard():
    assert __debug__ and not Path("PAUSE").exists() and not Path("BUILDING").exists()
    assert sha("pick_high.py") == collector and sha("../work/portable/hybrid/yam108.usda") == stage
    assert sha("high01/attempts.json") == "710332f1058bba3b60a12ea35024ccebffaf8806977a77a57594956fe9796aa1"
    assert sha("offsets.json") == "6017cbb9b2110a5f9ad9bb3acf68e15f20ba101b4a8ecb5f362aac02ca58533b"
    assert sha("tall03/attempts.json") == "7ad9d3efb3ece49af933e1d99adbaa8c072c640dc30663723c4f3d38865764d3"
    assert read("high01/progress.json")["completed"] == 30
    for i in range(2):
        assert Path("t03_%d/done_tall03.json" % i).exists()
        w = Path("w%d" % i)
        assert not (w/"job.json").exists() and not (w/"stop").exists()
        assert (w/"done_high01.json").exists() and not (Path("/proc")/(w/"pid").read_text().strip()).exists()


def plan(i):
    source = Path("w%d/done_paired01.json" % i)
    assert sha(source) == ("dc8a9e49cdb0ace1e1e5f39472e8d5b67f2baf1cbdd88a167742969bad11da63",
                           "89e9023b73af18fba370d094987362e891b6635dbd2a0ea58b1f52bb4a72bee4")[i]
    groups = read(source)["groups"]
    for group in groups:
        assert len(group) == 8
        for row in group:
            k = row["sku"]
            row["variant"] = k
            if k in settings:
                row["adj"].update(settings[k])
    return dict(groups=groups, tag="wide04", file="pick_high.py", sha=collector,
                split="paired_regression_dev", finish=True, scene=stage)


def launch():
    locks = [open(n, "a") for n in ("plan.lock","audit.lock","wide04.lock")]
    for lock in locks:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    guard()
    assert sha("neck02/attempts.json")=="e4b7824e6b06aadb493d4623cd28aba68833794ac8896ce0762c918decc10285"
    assert not list(root.glob("*/job.json"))
    workers = [Path("d04_%d" % i) for i in range(2)]
    assert not any(w.exists() for w in workers)
    for i in range(2):
        with open("collector_%d.lock" % i, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    out.mkdir()
    jobs = [plan(i) for i in range(2)]
    keys = [(r["scale"],r["id"]) for job in jobs for group in job["groups"] for r in group]
    assert sorted(keys) == [(s,k) for s in (1,2) for k in range(180)]
    publish(out/"plan.json", dict(jobs=jobs, source=sha(__file__), settings=settings))
    children = []
    for i, w in enumerate(workers):
        guard()
        proc = subprocess.Popen(["bash", "run.sh", str(i), "8", str(w), str((13300,8000)[i])])
        children.append(proc)
        limit = time.monotonic()+420
        while time.monotonic() < limit:
            assert proc.poll() is None, (i,proc.returncode)
            if (w/"kit.log").exists() and "PICK_READY" in (w/"kit.log").read_text(errors="replace"):
                break
            time.sleep(3)
        else:
            raise TimeoutError(w)
        pose = read(w/"pose1.json")
        assert pose["N"] == 8 and pose["card"] == 1 and pose["stage"] == stage
        assert not (w/"stop").exists() and not (w/"job.json").exists()
        guard()
        publish(w/"job.json", jobs[i])
        print("DISPATCH", w, proc.pid, flush=True)
    codes = [proc.wait() for proc in children]
    assert codes == [0,0], codes
    audit()


def audit():
    assert read(out/"plan.json")["source"] == sha(__file__)
    rows = []
    for i in range(2):
        w = Path("d04_%d" % i)
        job = read(w/"done_wide04.json")
        assert job == plan(i)
        for k, group in enumerate(job["groups"]):
            rows.extend(verify(w/("wide04_%03d" % k)/"results.json", job, group))
    assert len({(r["variant"],r["scale"],r["seed"]) for r in rows}) == len(rows) == 360
    publish(out/"attempts.json", rows)
    print("WIDE_FINISHED", [sum(r["ok"] for r in rows if r["variant"] == i) for i in range(36)], flush=True)


def verify(path,job,group):
 assert shutil.disk_usage(root).free>30*2**30
 folder=path.parent
 doc=read(path)
 assert doc['stage']==stage==job['scene'] and doc['stream'] and doc['collector']==job['sha']==sha(root/job['file'])
 assert doc['physics_hz']==240 and doc['control_hz']==20 and doc['sha']==sha(folder/'motion.npz')
 assert job['tag']==doc['tag'] and job['file']=='pick_high.py' and doc['tag']=='wide04'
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
  if j.get('padding'):continue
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


if __name__ == "__main__":
    if sys.argv[1:] == ["--audit"]:
        with open("wide04.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            audit()
    elif sys.argv[1:] == ["--launch"]:
        launch()
    else:
        guard()
        print("PLAN", [len(plan(i)['groups']) for i in range(2)])
