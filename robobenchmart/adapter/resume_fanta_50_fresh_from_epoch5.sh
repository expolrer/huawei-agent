#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 <gpu-id>" >&2
  exit 2
fi

gpu="$1"
adapter="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dex_root="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
train="$adapter/data/fanta_100/train_50.zarr"
validation="$adapter/data/fanta_100/val_50.zarr"
source="$adapter/outputs/fetch_fixed_fanta_train50_fresh_v3/checkpoints/latest.ckpt"
output="$adapter/outputs/fetch_fixed_fanta_train50_fresh_from_epoch5_v4"

test -f "$train/.zgroup"
test -f "$validation/.zgroup"
test -s "$source"
if [[ -e "$output/.hydra/config.yaml" || -e "$output/checkpoints/latest.ckpt" ]]; then
  echo "Refusing to overwrite an existing training run: $output" >&2
  exit 1
fi

mkdir -p "$output"
cd "$dex_root"
exec env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  PYTHONPATH="$adapter${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -n dexgraspvla python -u train.py \
  --config-name train_single_arm_adjust_bottle_workspace \
  "task=adjust_bottle_left" \
  "task.name=pick_to_basket_fanta_fixed_fetch" \
  "task.dataset_paths=[$train]" \
  "task.dataset._target_=fanta_train_val_dataset.FantaTrainValDataset" \
  "+task.dataset.validation_zarr_path=$validation" \
  "task.dataset.val_ratio=0" \
  "_target_=warm_start_fanta_workspace.WarmStartFantaWorkspace" \
  "+fanta_init_checkpoint=$source" \
  "hydra.run.dir=$output" \
  "logging.project=dexgraspvla_fetch_fixed_fanta" \
  "logging.group=fetch_fixed_fanta_train50_resume" \
  "logging.name=fetch_fixed_fanta_train50_fresh_from_epoch5_v4" \
  "training.num_epochs=119" \
  "training.lr_warmup_steps=1000" \
  "training.val_every=10" \
  "training.checkpoint_every=5" \
  "training.sample_every=20" \
  "optimizer.lr=0.0001" \
  "dataloader.num_workers=3" \
  "val_dataloader.num_workers=2"
