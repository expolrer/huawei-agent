"""Train a single-frame, geometry-specific depth DiT from verified grasp/exit episodes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from depth_grasp_contract import ACTION_HORIZON, EXECUTION_CHUNK, action_window, save_json
from depth_grasp_action_encoding import ABSOLUTE, OBSERVED_RELATIVE, relative_targets

class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn=nn.MultiheadAttention(width,4,batch_first=True)
        self.a=nn.LayerNorm(width,elementwise_affine=False)
        self.b=nn.LayerNorm(width,elementwise_affine=False)
        self.mlp=nn.Sequential(nn.Linear(width,width*3),nn.GELU(),nn.Linear(width*3,width))
        self.condition=nn.Sequential(nn.SiLU(),nn.Linear(width,6*width))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)
    def forward(self,x,cond):
        sa,ma,ga,sb,mb,gb=self.condition(cond).unsqueeze(1).chunk(6,dim=-1)
        y=self.a(x)*(1+ma)+sa
        x=x+ga*self.attn(y,y,y,need_weights=False)[0]
        return x+gb*self.mlp(self.b(x)*(1+mb)+sb)

def camera(channels,width):
    return nn.Sequential(nn.Conv2d(channels,32,5,2,2),nn.GroupNorm(4,32),nn.SiLU(),
        nn.Conv2d(32,48,3,2,1),nn.GroupNorm(4,48),nn.SiLU(),
        nn.Conv2d(48,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),
        nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(1024,width))

class DepthDiT(nn.Module):
    def __init__(self,width=128,state_size=17):
        super().__init__()
        if state_size<17:
            raise ValueError("The original 17 robot and shelf state components are required")
        self.head=camera(4,width)
        self.wrist=camera(3,width)
        self.state=nn.Sequential(nn.Linear(17,width),nn.SiLU(),nn.Linear(width,width))
        self.time=nn.Embedding(100,width)
        self.merge=nn.Sequential(nn.Linear(4*width,width),nn.SiLU(),nn.Linear(width,width))
        self.input=nn.Linear(8,width)
        self.position=nn.Parameter(torch.randn(1,ACTION_HORIZON,width)*.02)
        self.blocks=nn.ModuleList([Block(width) for _ in range(4)])
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,8))
        if state_size>17:
            # Preserve both the shared weights and the RNG stream of a same-seed baseline.
            with torch.random.fork_rng(devices=[]):
                expanded=nn.Linear(state_size,width)
            with torch.no_grad():
                expanded.weight.zero_()
                expanded.weight[:,:17].copy_(self.state[0].weight)
                expanded.bias.copy_(self.state[0].bias)
            self.state[0]=expanded
    def forward(self,noisy,t,head,wrist,state):
        ctx=self.merge(torch.cat([self.head(head),self.wrist(wrist),self.state(state),self.time(t)],dim=-1))
        x=self.input(noisy)+self.position
        for b in self.blocks:x=b(x,ctx)
        return self.out(x)

def cosine_schedule(device):
    t=torch.linspace(0,1,101,device=device)
    c=torch.cos((t+.008)/1.008*math.pi/2)**2
    beta=(1-c[1:]/c[:-1]).clamp(1e-5,.999)
    return (1-beta).cumprod(0)

def depth_input(p, i, side):
    z=p[f"{side}_depth_fused_mm"][i].astype(np.float32)*.001
    v=p[f"{side}_valid_fused"][i].astype(np.float32)
    channels=[np.clip(z,0,3.5 if side=="head" else 1.8),p[f"{side}_valid_raw"][i].astype(np.float32),v]
    if side=="head":channels.append(p["head_mask"][i].astype(np.float32))
    return F.interpolate(torch.from_numpy(np.stack(channels))[None],size=(96,96),mode="nearest")[0]

def state_input(p,i,additional=None):
    slot=p["slot_in_arm"][i]
    orient=slot[:3,:2].T.reshape(6)
    base=np.r_[p["state"][i],slot[:3,3],orient].astype(np.float32)
    return base if additional is None else np.concatenate((base,additional))


def normalized_state(p,i,stats,features=None):
    x=(state_input(p,i,features)-stats["state_mean"])/stats["state_std"]
    if features is not None and features[-1]==0.:
        x[-len(features):-1]=0.
    return x

class Episodes(torch.utils.data.Dataset):
    def __init__(self,root,records,stats,*,action_encoding=ABSOLUTE,target_features=None):
        self.items=[]
        self.episodes=[]
        self.stats=stats
        if action_encoding not in {ABSOLUTE, OBSERVED_RELATIVE}:
            raise ValueError("Unknown training action representation")
        self.action_encoding=action_encoding
        for rec in records:
            with np.load(root/rec["file"],allow_pickle=False) as f:
                data={k:f[k] for k in f.files if k in
                    {"state","action","slot_in_arm","head_mask"} or
                    (("_valid_" in k or k.endswith("_fused_mm")) and not k.startswith("meta_"))}
            assert len(data["action"])==rec["frames"]
            if target_features is not None:
                features=target_features[rec["file"]]
                if len(features)!=rec["frames"]:
                    raise ValueError("Target features do not align with recorded actions")
                data["target_features"]=features
            self.items.extend((len(self.episodes),i) for i in range(len(data["action"])))
            self.episodes.append(data)
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        ep,t=self.items[i];p=self.episodes[ep]
        a,valid=action_window(p["action"],t)
        if self.action_encoding==OBSERVED_RELATIVE:
            a=relative_targets(a,p["state"][t])
        s=self.stats
        features=p["target_features"][t] if "target_features" in p else None
        return (depth_input(p,t,"head"),depth_input(p,t,"wrist"),
            torch.from_numpy(normalized_state(p,t,s,features)),
            torch.from_numpy((a-s["action_mean"])/s["action_std"]),torch.from_numpy(valid))

def train_only_stats(root,records,*,target_features=None):
    ss,aa=[],[]
    for rec in records:
        with np.load(root/rec["file"],allow_pickle=False) as f:
            features=target_features[rec["file"]] if target_features is not None else None
            ss.append(np.stack([state_input(f,i,features[i] if features is not None else None)
                                for i in range(len(f["state"]))]))
            aa.append(f["action"])
    result={}
    for k,v in (("state",ss),("action",aa)):
        x=np.concatenate(v,axis=0)
        result[k+"_mean"]=x.mean(0,dtype=np.float64).astype(np.float32)
        result[k+"_std"]=np.maximum(x.std(0,dtype=np.float64),.02).astype(np.float32)
        if k=="state" and target_features is not None:
            visible=x[x[:,-1]==1.,17:-1]
            if not len(visible):
                raise ValueError("Training records have no valid additional observations")
            result["state_mean"][17:-1]=visible.mean(axis=0,dtype=np.float64)
            result["state_std"][17:-1]=np.maximum(visible.std(axis=0,dtype=np.float64),.02)
            result["state_mean"][-1]=0.
            result["state_std"][-1]=1.
    return result

def train_epoch(model,loader,alpha,device,optimizer=None,seed=1337):
    model.train(optimizer is not None)
    total=count=0.
    rng=torch.Generator(device=device).manual_seed(seed)
    with torch.set_grad_enabled(optimizer is not None):
        for h,w,x,a,valid in loader:
            h,w,x,a,valid=(q.to(device) for q in (h,w,x,a,valid))
            step=torch.randint(len(alpha),(len(a),),device=device,generator=rng)
            noise=torch.randn(a.shape,device=device,generator=rng)
            coeff=alpha[step,None,None]
            z=a*coeff.sqrt()+noise*(1-coeff).sqrt()
            loss=((model(z,step,h,w,x)-noise).square()*valid[...,None]).sum()/valid.sum()/8
            if not torch.isfinite(loss):raise FloatingPointError("nonfinite diffusion loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            n=float(valid.sum())
            total+=float(loss.detach())*n;count+=n
    return total/count


def restore_training(path, model, optimizer, contract, steps_per_epoch):
    record=torch.load(path,map_location="cpu",weights_only=True)
    if record.get("smoke_only") is not False or any(record.get(k)!=v for k,v in contract.items()):
        raise ValueError("Checkpoint does not match the formal training protocol and episode split")
    epoch=record["epoch"]
    if not isinstance(epoch,int) or epoch<1:
        raise ValueError("Invalid checkpoint epoch")
    history=record.get("metrics")
    if history is None:
        history=json.loads(path.with_name("metrics.json").read_text())
    if [m["epoch"] for m in history]!=list(range(1,epoch+1)) or not all(
            math.isfinite(m[key]) for m in history
            for key in ("train_epsilon_mse","validation_epsilon_mse")):
        raise ValueError("Metrics do not match the checkpoint history")
    shapes={"state_mean":(17,),"state_std":(17,),"action_mean":(8,),"action_std":(8,)}
    stats=record["normalizer"]
    if stats.keys()!=shapes.keys() or any(
            stats[k].shape!=shape or not torch.isfinite(stats[k]).all() or
            (k.endswith("_std") and not (stats[k]>0).all()) for k,shape in shapes.items()):
        raise ValueError("Invalid checkpoint normalizer")
    model.load_state_dict(record["model"],strict=True)
    optimizer.load_state_dict(record["optimizer"])
    if len(optimizer.state)!=sum(len(g["params"]) for g in optimizer.param_groups) or {
            int(s["step"].item()) for s in optimizer.state.values()}!={epoch*steps_per_epoch}:
        raise ValueError("AdamW update count does not match checkpoint epoch")
    return epoch,history,{k:v.numpy() for k,v in stats.items()}


def save_checkpoint(record,path):
    tmp=path.with_suffix(".partial")
    torch.save(record,tmp)
    tmp.replace(path)


def preparation_exclusions(root, audit, train):
    protocol = json.loads((audit / "protocol.json").read_text())
    rows = json.loads((audit / "summary.json").read_text())
    source_digest = hashlib.sha256((root / "progress.json").read_bytes()).hexdigest()
    if (protocol["verified_manifest_sha256"] != source_digest or len(rows) != 50
            or len({r["id"] for r in rows}) != 50 or
            json.loads((audit / "finished.json").read_text())["cases"] != 50):
        raise ValueError("Expected completed preparation audit for the same source")
    ids = {r["id"] for r in rows if r["split"] == "train" and r.get("matched_first_frame")
           and r["unscored_preparation_exceeds_guards"]}
    if len(ids) != 5 or not ids <= {r["job"]["id"] for r in train}:
        raise ValueError("Unexpected preparation-audit training roster")
    return ids


def verified_recaptures(root, audit, report, train, excluded):
    from assemble_depth_grasp_cohort import validate_episode

    manifest = json.loads(report.read_text())
    originals = {r["job"]["id"]: r["job"] for r in train if r["job"]["id"] in excluded}
    sha256 = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if (manifest["protocol"] != "guarded_training_replay_v1"
            or manifest["original_progress_sha256"] != sha256(root / "progress.json")
            or manifest["audit_summary_sha256"] != sha256(audit / "summary.json")
            or manifest["attempted_ids"] != sorted(excluded)):
        raise ValueError("Replay report does not match the original training data and preparation audit")
    attempts = manifest["attempts"]
    if sorted(r["id"] for r in attempts) != sorted(excluded):
        raise ValueError("Missing or duplicate training recapture outcomes")
    passed = {r["id"] for r in attempts if r["result"] == "replay_verified"}
    replacements = {}
    for rec in manifest["records"]:
        ident = rec["job"]["id"]
        evidence = rec["replay"]
        path = Path(rec["file"])
        if (ident not in passed or ident in replacements or rec["job"] != originals[ident]
                or not evidence["held_clear"] or not evidence["state_depth_mask_aligned"]
                or evidence["frames"] != rec["frames"] or rec["status"] != "accepted"
                or not path.is_absolute() or path.name != f"ep_{ident:03d}.npz"
                or rec["sha256"] != sha256(path)):
            raise ValueError(f"Unsafe or invalid recapture for original train ID {ident}")
        validate_episode(rec, path)
        replacements[ident] = rec
    if not replacements or passed != replacements.keys():
        raise ValueError("No complete, independently verified recapture set")
    return replacements


def screen_full_replay(root, folder, replay_report, training, validation):
    sha256=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    protocol=json.loads((folder/"protocol.json").read_text())
    observed=json.loads((folder/"summary.json").read_text())
    finished=json.loads((folder/"finished.json").read_text())
    declared=protocol["training_ids"]
    val_declared=protocol["validation_ids"]
    by_id={r["job"]["id"]:r for r in training}
    val_by_id={r["job"]["id"]:r for r in validation}
    if (protocol["protocol"]!="recorded_full_action_guard_audit_v1" or sorted(by_id)!=declared
            or not set(val_declared)<=val_by_id.keys() or len(val_declared)!=7
            or protocol["original_progress_sha256"]!=sha256(root/"progress.json")
            or protocol["replay_report_sha256"]!=sha256(replay_report)
            or sorted(x["id"] for x in observed)!=sorted(declared+val_declared)
            or finished!={"cases":len(observed),"train":len(declared),"validation":len(val_declared)}):
        raise ValueError("Full audit does not match the current data or is incomplete")
    reject,uncertain,baseline_motion={},{},[]
    for row in observed:
        ident=row["id"]
        expected=by_id if ident in by_id else val_by_id
        reference=expected[ident]
        if (row["sha256"]!=reference["sha256"] or row["split"]!=reference["job"]["split"]):
            raise ValueError(f"Full audit uses a different recording for ID {ident}")
        if ident not in by_id:
            continue
        if row["outcome"]=="replay_verified":
            if row.get("recollected"):
                valid=row.get("held_clear") and row.get("frames")==reference["frames"]
            else:
                valid=row.get("retained_through_exit") and row.get("steps")==reference["frames"]
            if not valid:
                raise ValueError(f"Full replay success has incomplete physical evidence for ID {ident}")
            continue
        start_checked=bool(row.get("initial_check")) and row.get("max_pre_step_state_error",float("inf"))<=1e-5
        idle=row.get("matched_idle",{})
        pair=row.get("paired_action_vs_idle")
        full_pair=(start_checked and row.get("retained_through_exit") and idle.get("same_start_stock")
                   and idle.get("outcome")=="replay_verified" and pair is not None
                   and pair["full_paired_steps"]==reference["frames"] and pair["full_paired_substeps"]>0)
        if row["outcome"]=="physical_guard_rejected" and start_checked and row.get("error"):
            reject[ident]=row["error"]
        elif row["outcome"]=="baseline_motion_only" and full_pair and pair["first_difference"] is None:
            baseline_motion.append(ident)
        elif row["outcome"]=="future_stock_motion" and full_pair and pair["first_difference"]:
            reject[ident]=pair["first_difference"]
        elif (row["outcome"]=="future_stock_motion" and start_checked and row.get("first_future_motion")
              and idle.get("same_start_stock") and idle.get("outcome")=="replay_verified"
              and idle.get("first_future_motion") is None and idle["steps"]>=row["first_future_motion"]["step"]):
            reject[ident]=row["first_future_motion"]["error"]
        else:
            uncertain[ident]=row["outcome"]
    kept=[r for r in training if r["job"]["id"] not in reject]
    strata={(r["job"]["level"],r["job"]["row"]) for r in training}
    kept_strata={(r["job"]["level"],r["job"]["row"]) for r in kept}
    decision=dict(confirmed_exclusions=reject,unresolved=uncertain,baseline_motion_ids=sorted(baseline_motion),
                  kept_train_ids=[r["job"]["id"] for r in kept],
                  validation_ids=sorted(val_by_id),lost_strata=sorted(strata-kept_strata),
                  full_audit_sha256=sha256(folder/"summary.json"),
                  retrain=bool(reject and not uncertain and strata==kept_strata))
    return kept,decision


def train(args):
    root=args.data
    planned=json.loads((root/"plan.json").read_text())
    progress=json.loads((root/"progress.json").read_text())
    plan_by_id={j["id"]:j for j in planned}
    ids_in_progress=[r["job"]["id"] for r in progress]
    if len(plan_by_id)!=len(planned) or len(set(ids_in_progress))!=len(ids_in_progress):
        raise ValueError("Duplicate episode IDs")
    if any(plan_by_id.get(r["job"]["id"])!=r["job"] for r in progress):
        raise ValueError("Outcome does not match the locked cohort")
    if args.resume_from and (args.smoke or args.diagnostic_fit):
        raise ValueError("Resume requires the formal 50-episode cohort")
    if args.diagnostic_fit:
        tr=[r for r in progress if r["status"]=="accepted" and r["job"]["split"]=="diagnostic"]
        va=[]
    elif args.smoke:
        rec=[r for r in progress if r["status"]=="accepted"]
        if len(rec)<2:raise ValueError("Need >=2 real accepted episodes, no synthetic smoke fallback")
        tr,va=rec[:1],rec[1:2]
    else:
        if (len(planned)!=50 or set(ids_in_progress)!=plan_by_id.keys() or
                any(r["status"]!="accepted" for r in progress)):
            raise ValueError("A 50-demo checkpoint requires all 50 fixed episodes to pass")
        from assemble_depth_grasp_cohort import validate_episode
        for record in progress:
            path=root/record["file"]
            if (args.resume_from or args.preparation_audit) and (not record.get("sha256") or
                    hashlib.sha256(path.read_bytes()).hexdigest()!=record["sha256"]):
                raise ValueError(f"Recording did not match its verified hash: {path}")
            validate_episode(record,path)
        tr=[r for r in progress if r["job"]["split"]=="train" and r["job"]["geometry"]==args.geometry]
        va=[r for r in progress if r["job"]["split"]=="validation" and r["job"]["geometry"]==args.geometry]
    if not tr or (not va and not args.diagnostic_fit):
        raise ValueError("Geometry needs distinct train and validation episodes")
    if args.verified_recaptures and not args.preparation_audit:
        raise ValueError("Recaptures require the original preparation audit")
    excluded, replacements = set(), {}
    if args.preparation_audit:
        if args.resume_from or args.smoke or args.diagnostic_fit:
            raise ValueError("Preparation-audited training is a from-scratch run on the verified split")
        excluded = preparation_exclusions(root, args.preparation_audit, tr)
        if args.verified_recaptures:
            replacements = verified_recaptures(root, args.preparation_audit, args.verified_recaptures, tr, excluded)
        tr = [replacements.get(r["job"]["id"], r) for r in tr
              if r["job"]["id"] not in excluded or r["job"]["id"] in replacements]
    full_screen=None
    if args.full_replay_audit:
        if not (args.preparation_audit and args.verified_recaptures and args.replay_screen_receipt):
            raise ValueError("Full replay screening requires the same preparation, recapture, and receipt paths")
        tr,full_screen=screen_full_replay(root,args.full_replay_audit,args.verified_recaptures,tr,va)
        save_json(args.replay_screen_receipt,full_screen)
        print("FULL_REPLAY_TRAINING_DECISION",json.dumps(full_screen),flush=True)
        if not full_screen["retrain"]:
            return
    ids=lambda rows:{r["job"]["actor"] for r in rows}
    assert not ids(tr)&ids(va)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    device=torch.device(args.device)
    model=DepthDiT().to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    contract=dict(geometry=args.geometry,horizon=ACTION_HORIZON,chunk=EXECUTION_CHUNK,
                  training_episode_ids=[r["job"]["id"] for r in tr],
                  validation_episode_ids=[r["job"]["id"] for r in va],
                  train_episode_count=len(tr),validation_episode_count=len(va))
    if args.preparation_audit:
        contract.update(preparation_audit_sha256=hashlib.sha256(
            (args.preparation_audit / "summary.json").read_bytes()).hexdigest(),
            excluded_preparation_failure_ids=sorted(excluded))
    if args.verified_recaptures:
        contract.update(replay_report_sha256=hashlib.sha256(args.verified_recaptures.read_bytes()).hexdigest(),
                        recaptured_train_ids=sorted(replacements),
                        recaptured_train_sha256={str(i): r["sha256"] for i,r in replacements.items()})
    if full_screen:
        contract.update(full_replay_audit_sha256=full_screen["full_audit_sha256"],
                        excluded_full_replay_ids=sorted(full_screen["confirmed_exclusions"]))
    batch_size=16
    steps_per_epoch=math.ceil(sum(r["frames"] for r in tr)/batch_size)
    start,log=0,[]
    if args.resume_from:
        if (len(tr),len(va))!=(41,9):
            raise ValueError("Resume requires the original 41/9 split")
        start,log,stats=restore_training(args.resume_from,model,optim,contract,steps_per_epoch)
        if args.epochs<=start:
            raise ValueError("Target epoch must exceed the saved epoch")
    else:
        stats=train_only_stats(root,tr)
    args.output.mkdir(parents=True,exist_ok=False)
    best=min((m for m in log if m["validation_epsilon_mse"] is not None),
             key=lambda m:m["validation_epsilon_mse"],default=None)
    if args.resume_from:
        candidates=(args.resume_from,args.resume_from.with_name("best_val.pt"))
        for candidate in candidates:
            if candidate.is_file():
                payload=torch.load(candidate,map_location="cpu",weights_only=True)
                if payload["epoch"]==best["epoch"] and all(payload.get(k)==v for k,v in contract.items()):
                    shutil.copyfile(candidate,args.output/"best_val.pt")
                    save_json(args.output/"best_validation.json",best)
                    break
        else:
            raise ValueError("Best validation checkpoint from prior history is missing")
        save_json(args.output/"metrics.json",log)
        print("RESUMED",json.dumps(dict(epoch=start,optimizer_updates=start*steps_per_epoch,
                                       lr=[g["lr"] for g in optim.param_groups])),flush=True)
    shuffle=torch.Generator()
    train_loader=torch.utils.data.DataLoader(Episodes(root,tr,stats),batch_size=batch_size,
                                            shuffle=True,generator=shuffle,num_workers=0)
    val_loader=torch.utils.data.DataLoader(Episodes(root,va,stats),batch_size=batch_size,num_workers=0)
    alpha=cosine_schedule(device)
    for epoch in range(start,args.epochs):
        shuffle.manual_seed(42+epoch)
        print("EPOCH_START",epoch+1,flush=True)
        fit=train_epoch(model,train_loader,alpha,device,optim,seed=42+epoch)
        val=train_epoch(model,val_loader,alpha,device) if va else None
        log.append({"epoch":epoch+1,"train_epsilon_mse":fit,"validation_epsilon_mse":val})
        record={"model":model.state_dict(),"optimizer":optim.state_dict(),"epoch":epoch+1,
                "normalizer":{k:torch.from_numpy(a) for k,a in stats.items()},
                **contract,"metrics":log,
                "smoke_only":args.smoke or args.diagnostic_fit,"hardware_deployment_ready":False}
        save_checkpoint(record,args.output/"latest.pt")
        if val is not None and (best is None or val<best["validation_epsilon_mse"]):
            best=log[-1]
            save_checkpoint(record,args.output/"best_val.pt")
            save_json(args.output/"best_validation.json",best)
        save_json(args.output/"metrics.json",log)
        print("RESULT",json.dumps(log[-1]),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--geometry",default="upright_round")
    p.add_argument("--epochs",type=int,default=1,help="Total epoch target, including saved epochs")
    p.add_argument("--resume-from",type=Path)
    p.add_argument("--preparation-audit",type=Path)
    p.add_argument("--verified-recaptures",type=Path,help="Only replacements certified by independent simulator replay")
    p.add_argument("--full-replay-audit",type=Path)
    p.add_argument("--replay-screen-receipt",type=Path)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--diagnostic-fit",action="store_true",help="Fit diagnostic episodes without validation")
    train(p.parse_args())
