"""Simulation only: torchrun --standalone --nproc_per_node=2 code.*/train88.py DATASET OUTPUT [--resume]."""
import argparse
import csv
from datetime import timedelta
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

if __package__:
    from . import obs88
else:
    import obs88

ACTION_HORIZON = 16
TICKS = 179
KEYS = ("state", "head_mask", "head_depth_fused_mm", "head_valid_raw",
        "head_valid_fused", "wrist_depth_fused_mm", "wrist_valid_raw", "wrist_valid_fused")

# Adapted from train_depth_grasp_dit, without the shelf state or simulator imports.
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
    def __init__(self,width=128):
        super().__init__()
        self.head=camera(4,width)
        self.wrist=camera(3,width)
        self.state=nn.Sequential(nn.Linear(8,width),nn.SiLU(),nn.Linear(width,width))
        self.time=nn.Embedding(100,width)
        self.merge=nn.Sequential(nn.Linear(4*width,width),nn.SiLU(),nn.Linear(width,width))
        self.input=nn.Linear(8,width)
        self.position=nn.Parameter(torch.randn(1,ACTION_HORIZON,width)*.02)
        self.blocks=nn.ModuleList([Block(width) for _ in range(4)])
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,8))
    def observe(self,head,wrist,state):
        return torch.cat([self.head(head),self.wrist(wrist),self.state(state)],dim=-1)

    def forward(self,noisy,t,head,wrist,state):
        return self.denoise(noisy,t,self.observe(head,wrist,state))

    def denoise(self,noisy,t,obs):
        ctx=self.merge(torch.cat([obs,self.time(t)],dim=-1))
        x=self.input(noisy)+self.position
        for b in self.blocks:x=b(x,ctx)
        return self.out(x)

def cosine_schedule(device):
    t=torch.linspace(0,1,101,device=device)
    c=torch.cos((t+.008)/1.008*math.pi/2)**2
    beta=(1-c[1:]/c[:-1]).clamp(1e-5,.999)
    return (1-beta).cumprod(0)


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def cache_episode(src, path):
    if path.exists():
        return
    with np.load(src, allow_pickle=False) as f:
        raw = {k: f[k] for k in KEYS}
        actions = f["action"].astype(np.float32)
    q = raw["state"].astype(np.float32)
    if q.shape != (TICKS, 8) or actions.shape != q.shape:
        raise ValueError(f"Unexpected state/action shape in {src}")
    images = np.empty((TICKS, 7, 96, 96), np.float16)
    states = np.empty_like(q)
    for i in range(TICKS):
        head, wrist, states[i] = obs88.encode({k: v[i] for k, v in raw.items()})
        images[i, :4], images[i, 4:] = head, wrist
    if not all(np.isfinite(x).all() for x in (images, states, actions, q)):
        raise ValueError(f"Nonfinite episode {src}")
    atomic_save(tuple(map(torch.from_numpy, (images, states, q, actions))), path)


def prepare(root, out, rank, world):
    cache = out / "obs-cache"
    cache.mkdir(parents=True, exist_ok=True)
    version = Path(obs88.__file__).read_bytes() + b"fp16-v1"
    paths = {"train": [], "val": []}
    with (root / "planned.csv").open(encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            split = row["split"]
            if split == "test":
                continue
            src = root / "accepted" / f"{i:03}" / "ep.npz"
            stat = src.stat()
            key = hashlib.sha256(version + f"{src.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()
            path = cache / f"{i:03}-{key[:20]}.pt"
            paths[split].append(path)
            if i % world == rank:
                cache_episode(src, path)
    if world > 1:
        dist.barrier()
    if not all(paths.values()):
        raise ValueError("Need training and validation episodes")
    return paths


class Episodes(Dataset):
    def __init__(self, paths, *, controller_dwell=False):
        self.items = []
        # Keep every command in each chunk. Only omit predictions while the
        # controller holds the closed jaw, resuming at the first lift command.
        self.starts = torch.arange(TICKS)
        if controller_dwell:
            self.starts = self.starts[(self.starts <= 109) | (self.starts >= 123)]
        idx = self.starts[:, None] + torch.arange(ACTION_HORIZON)
        self.valid = idx < TICKS
        for path in paths:
            images, states, q, actions = torch.load(path, mmap=True, weights_only=True)
            if controller_dwell and not (
                (actions[:109,7] >= 0).all() and actions[109,7] < 0
                and (actions[109:123] == actions[109]).all()
                and (actions[123,:7] != actions[122,:7]).any()
            ):
                raise ValueError(f"Unexpected close/hold/lift sequence: {path}")
            targets = actions[idx.clamp_max(TICKS - 1)]
            targets[:, :, :7] -= q[self.starts, None, :7]
            self.items.append((images, states[self.starts], targets))

    def stats(self):
        s = torch.cat([x[1] for x in self.items])
        a = torch.cat([x[2][self.valid] for x in self.items])
        return tuple(v for x in (s, a) for v in (x.mean(0), x.std(0).clamp_min(1e-4)))

    def __len__(self):
        return len(self.items) * len(self.starts)

    def __getitem__(self, index):
        ep, i = divmod(index, len(self.starts))
        images, states, targets = self.items[ep]
        return images[self.starts[i]], states[i], targets[i], self.valid[i]


def epoch(model, loader, stats, alpha, seed, optimizer=None):
    device = alpha.device
    train = optimizer is not None
    model.train(train)
    sm, ss, am, std = stats
    rng = torch.Generator(device=device).manual_seed(seed)
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.set_grad_enabled(train):
        for batch in loader:
            images, s, a, valid = (v.to(device, non_blocking=True) for v in batch)
            images = images.float()
            mask = valid.unsqueeze(-1)
            t = torch.randint(len(alpha), (len(a),), device=device, generator=rng)
            noise = torch.randn(a.shape, device=device, generator=rng)
            c = alpha[t, None, None]
            z = c.sqrt() * ((a - am) / std) + (1 - c).sqrt() * noise
            z = torch.where(mask, z, noise)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                pred = model(z, t, images[:, :4], images[:, 4:], (s - sm) / ss)
            err = ((pred.float() - noise).square().mean(-1) * valid).sum()
            count = valid.sum()
            totals += torch.stack((err.detach(), count))
            if train:
                # DDP averages gradients; weight by global valid steps, not local means.
                denom = count.clone()
                if dist.is_initialized():
                    dist.all_reduce(denom)
                    denom = denom.float() / dist.get_world_size()
                optimizer.zero_grad(set_to_none=True)
                (err / denom).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
    if dist.is_initialized():
        dist.all_reduce(totals)
    loss = (totals[0] / totals[1]).item()
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite diffusion loss")
    return loss


def load_policy(checkpoint_path, device):
    device = torch.device(device)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    net = DepthDiT()
    net.load_state_dict(ckpt["model"])
    net.to(device).eval()
    sm, ss, am, std = (v.to(device) for v in ckpt["stats"])
    alpha = cosine_schedule(device)
    # Fixed initial noise and deterministic DDIM keep replans repeatable.
    initial = torch.randn((1, ACTION_HORIZON, 8), generator=torch.Generator().manual_seed(88)).to(device)
    steps = list(range(99, -1, -5)) + [0]
    schedule = [(torch.tensor([i], device=device), alpha[i], alpha[j] if j >= 0 else alpha.new_tensor(1.))
                for i, j in zip(steps, steps[1:] + [-1])]

    @torch.inference_mode()
    def policy(frame):
        h, w, s = (torch.as_tensor(x, device=device)[None] for x in obs88.encode(frame))
        obs = net.observe(h.half().float(), w.half().float(), (s - sm) / ss)
        z = initial
        for t, c, prev in schedule:
            eps = net.denoise(z, t, obs)
            clean = ((z - (1 - c).sqrt() * eps) / c.sqrt()).clamp(-6, 6)
            z = prev.sqrt() * clean + (1 - prev).sqrt() * eps
        commands = (z[0] * std + am).cpu().numpy()
        commands[:, :7] += np.asarray(frame["state"])[:7]
        commands[:, 7] = commands[:, 7].clip(-1, 1)
        if not np.isfinite(commands).all():
            raise FloatingPointError("Nonfinite policy command")
        return commands

    return policy


def train(args, device, rank, world):
    torch.set_num_threads(2)
    torch.manual_seed(88)
    paths = prepare(args.dataset, args.output, rank, world)
    contract = {k: [p.name for p in v] for k, v in paths.items()}
    if args.controller_dwell:
        contract["controller_dwell"] = [110,123]
    data, val = (Episodes(paths[k],controller_dwell=args.controller_dwell) for k in ("train", "val"))
    sampler = DistributedSampler(data, world, rank, seed=88, drop_last=True)
    opts = dict(batch_size=16 // world, pin_memory=device.type == "cuda")
    loader = DataLoader(data, sampler=sampler, drop_last=True, **opts)
    validation = DataLoader(val, sampler=range(rank, len(val), world), **opts)
    net = DepthDiT().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=.01)
    start, best = 0, math.inf
    if args.resume:
        record = torch.load(args.resume, map_location="cpu", weights_only=True)
        if record["contract"] != contract or record["world"] != world:
            raise ValueError("Resume dataset, encoder or world size changed")
        net.load_state_dict(record["model"])
        opt.load_state_dict(record["optimizer"])
        start, best = record["epoch"], record["best"]
        stats = record["stats"]
    else:
        stats = data.stats()
    stats = tuple(v.to(device) for v in stats)
    model = DistributedDataParallel(net, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else net
    alpha = cosine_schedule(device)
    for e in range(start + 1, args.epochs + 1):
        sampler.set_epoch(e)
        loss = epoch(model, loader, stats, alpha, 88 + e * world + rank, opt)
        # Unwrapped model allows unequal validation batch counts without padding.
        score = epoch(net, validation, stats, alpha, 1337 + rank)
        if rank == 0:
            improved = score < best
            best = min(best, score)
            record = dict(epoch=e, model=net.state_dict(), optimizer=opt.state_dict(),
                          stats=stats, contract=contract, world=world, best=best)
            if improved:
                atomic_save(record, args.output / "best.pt")
            atomic_save(record, args.output / "last.pt")
            print(f"epoch={e}/{args.epochs} train={loss:.6f} val={score:.6f} best={best:.6f}", flush=True)
        if world > 1:
            dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=125)
    parser.add_argument("--controller-dwell", action="store_true")
    parser.add_argument("--resume", nargs="?", const=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.resume is True:
        args.resume = args.output / "last.pt"
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world not in (1, 2):
        parser.error("Expected one process or two torchrun workers")
    cuda = args.device == "cuda"
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=2))
    try:
        train(args, device, dist.get_rank() if world > 1 else 0, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
