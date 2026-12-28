#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 <gpu-id>" >&2
  exit 2
fi
gpu="$1"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dex="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
dataset="$root/data/pilot_multi2_5each_v1"
source="$root/outputs/fetch_fixed_fanta_train50_fresh_from_epoch5_v4/checkpoints/latest.ckpt"
output="$root/outputs/pilot_multi2_5each_warm_v1"

test -s "$dataset/pilot_manifest.json"
test -s "$source"
for item in stars nestle; do
  test -f "$dataset/$item/train_5.zarr/.zgroup"
  test -f "$dataset/$item/val_5.zarr/.zgroup"
done
if [[ -e "$output/.hydra/config.yaml" || -e "$output/checkpoints/latest.ckpt" ]]; then
  echo "Refusing to overwrite existing run: $output" >&2
  exit 1
fi
mkdir -p "$output"
train_paths="$dataset/stars/train_5.zarr,$dataset/nestle/train_5.zarr"
val_paths="$dataset/stars/val_5.zarr,$dataset/nestle/val_5.zarr"
cd "$dex"
exec env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -n dexgraspvla python -u train.py \
  --config-name train_single_arm_adjust_bottle_workspace \
  'task=adjust_bottle_left' \
  'task.name=pick_to_basket_pilot_multi2_fixed_fetch' \
  "task.dataset_paths=[$train_paths]" \
  'task.dataset._target_=multi_item_train_val_dataset.MultiItemTrainValDataset' \
  "+task.dataset.validation_zarr_paths=[$val_paths]" \
  'task.dataset.val_ratio=0' \
  'policy.start_ckpt_path=null' \
  '_target_=warm_start_fanta_workspace.WarmStartFantaWorkspace' \
  "+fanta_init_checkpoint=$source" \
  "hydra.run.dir=$output" \
  'logging.project=dexgraspvla_fetch_multi_item' \
  'logging.group=pilot_multi2_5each_not_formal' \
  'logging.name=pilot_multi2_5each_warm_v1' \
  'training.num_epochs=10' \
  'training.lr_warmup_steps=100' \
  'training.val_every=2' \
  'training.checkpoint_every=2' \
  'training.sample_every=100' \
  'training.rollout_every=1000' \
  'optimizer.lr=0.00003' \
  'dataloader.num_workers=1' \
  'val_dataloader.num_workers=1'
