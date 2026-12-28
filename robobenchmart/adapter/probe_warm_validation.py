"""Check held-out batches on GPU0; never produce a training checkpoint."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import pickle
import sys

import dill
import hydra
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

from conservative_cuda_training import configure_backends


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batches < 1 or args.output.exists():
        raise ValueError("Need positive batch count and a new output file")
    root = Path(__file__).resolve().parent
    dex = Path(os.environ.get("DEXGRASPVLA_ROOT", str(Path.home() / "robot/dexgraspvla")))
    sys.path.insert(0, str(dex))
    configure_backends()
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("now", lambda pattern: datetime.now().strftime(pattern), replace=True)
    run = root / "outputs/fetch_fixed_multi5_warm150_v1"
    cfg = OmegaConf.load(run / ".hydra/config.yaml")
    OmegaConf.resolve(cfg)
    torch.manual_seed(cfg.training.seed)
    policy = hydra.utils.instantiate(cfg.policy)
    source = torch.load(cfg.fanta_init_checkpoint, map_location="cpu", pickle_module=dill)
    policy.load_state_dict(source["state_dicts"]["model"], strict=True)
    del source
    with (run / "normalizer.pkl").open("rb") as stream:
        policy.set_normalizer(pickle.load(stream))
    policy.to("cuda").eval()
    dataset = hydra.utils.instantiate(cfg.task.dataset).get_validation_dataset()
    loader = DataLoader(dataset, batch_size=cfg.val_dataloader.batch_size,
                        shuffle=False, num_workers=1, pin_memory=True)
    from controller.common.pytorch_util import dict_apply

    completed = 0
    with torch.no_grad():
        for index, batch in enumerate(loader):
            batch = dict_apply(batch, lambda value: value.to("cuda", non_blocking=False))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = policy(batch, training=False)
            torch.cuda.synchronize()
            if not torch.isfinite(loss).all():
                raise ValueError(f"Non-finite validation loss at batch {index}")
            completed += 1
            if completed % 32 == 0:
                print(json.dumps({"validation_batches": completed, "loss": loss.item()}), flush=True)
            if completed >= args.batches:
                break
    if completed != args.batches:
        raise ValueError("Not enough validation batches")
    result = {"passed": True, "batches": completed, "checkpoint": cfg.fanta_init_checkpoint,
              "trained_weights": False, "full_validation": False,
              "backend": "math_sdpa_no_mha_fastpath"}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
