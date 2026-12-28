#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 <gpu-id>" >&2
  exit 2
fi
gpu="$1"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dex="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
dataset="$root/data"
output="$root/outputs/fetch_fixed_multi2_scratch50_v1"
for item in stars nestle; do
  test -s "$dataset/${item}_75/split_manifest.json"
  test -f "$dataset/${item}_75/train_25.zarr/.zgroup"
  test -f "$dataset/${item}_75/val_50.zarr/.zgroup"
done
if [[ -e "$output/.hydra/config.yaml" || -e "$output/checkpoints/latest.ckpt" ]]; then
  echo "Refusing to overwrite existing run: $output" >&2
  exit 1
fi
mkdir -p "$output"
train_paths="$dataset/stars_75/train_25.zarr,$dataset/nestle_75/train_25.zarr"
val_paths="$dataset/stars_75/val_50.zarr,$dataset/nestle_75/val_50.zarr"
cd "$dex"
exec env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -n dexgraspvla python -u train.py \
  --config-name train_single_arm_adjust_bottle_workspace \
  'task=adjust_bottle_left' \
  'task.name=pick_to_basket_multi2_fixed_fetch_partial' \
  "task.dataset_paths=[$train_paths]" \
  'task.dataset._target_=multi_item_train_val_dataset.MultiItemTrainValDataset' \
  "+task.dataset.validation_zarr_paths=[$val_paths]" \
  'task.dataset.val_ratio=0' \
  '_target_=final_checkpoint_workspace.FinalScratchWorkspace' \
  'policy.start_ckpt_path=null' \
  "hydra.run.dir=$output" \
  'logging.project=dexgraspvla_fetch_multi_item' \
  'logging.group=multi2_fresh_mask_dit_pretrained_frozen_dino_partial' \
  'logging.name=fetch_fixed_multi2_scratch50_v1' \
  'training.num_epochs=100' \
  'training.resume=true' \
  'checkpoint.topk.k=1' \
  'training.val_every=10' \
  'training.checkpoint_every=5' \
  'training.sample_every=100' \
  'training.rollout_every=1000' \
  'dataloader.num_workers=2' \
  'val_dataloader.num_workers=1'
