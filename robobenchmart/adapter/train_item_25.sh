#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ! "$2" =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 <nivea|stars|nestle|slam> <gpu-id>" >&2
  exit 2
fi
item="$1"
case "$item" in nivea|stars|nestle|slam) ;; *) exit 2 ;; esac
gpu="$2"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dex="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
dataset="$root/data/${item}_75"
train="$dataset/train_25.zarr"
validation="$dataset/val_50.zarr"
source="$root/outputs/fetch_fixed_fanta_train50_fresh_from_epoch5_v4/checkpoints/latest.ckpt"
output="${FETCH_ITEM_TRAIN_OUTPUT:-$root/outputs/fetch_fixed_${item}_finetune25}"

test -f "$train/.zgroup"
test -f "$validation/.zgroup"
test -s "$dataset/split_manifest.json"
test -s "$source"
if [[ -e "$output/.hydra/config.yaml" || -e "$output/checkpoints/latest.ckpt" ]]; then
  echo "Refusing to overwrite existing run: $output" >&2
  exit 1
fi
mkdir -p "$output"
cd "$dex"
exec env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -n dexgraspvla python -u train.py \
  --config-name train_single_arm_adjust_bottle_workspace \
  'task=adjust_bottle_left' \
  "task.name=pick_to_basket_${item}_fixed_fetch" \
  "task.dataset_paths=[$train]" \
  'task.dataset._target_=multi_item_train_val_dataset.MultiItemTrainValDataset' \
  "+task.dataset.validation_zarr_paths=[$validation]" \
  'task.dataset.val_ratio=0' \
  '_target_=final_checkpoint_workspace.FinalWarmStartWorkspace' \
  "+fanta_init_checkpoint=$source" \
  "hydra.run.dir=$output" \
  'logging.project=dexgraspvla_fetch_multi_item' \
  'logging.group=fanta_weight_item_finetune25' \
  "logging.name=fetch_fixed_${item}_finetune25" \
  'training.num_epochs=75' \
  'training.resume=true' \
  'checkpoint.topk.k=1' \
  'training.lr_warmup_steps=500' \
  'training.val_every=5' \
  'training.checkpoint_every=5' \
  'training.sample_every=20' \
  'optimizer.lr=0.00003' \
  'dataloader.num_workers=3' \
  'val_dataloader.num_workers=2'
