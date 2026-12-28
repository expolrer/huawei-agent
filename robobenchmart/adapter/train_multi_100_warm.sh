#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 <gpu-id>" >&2
  exit 2
fi
gpu="$1"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dex="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
items=(nivea stars nestle slam)
train_paths=()
validation_paths=()
for item in "${items[@]}"; do
  dataset="$root/data/${item}_75"
  test -f "$dataset/train_25.zarr/.zgroup"
  test -f "$dataset/val_50.zarr/.zgroup"
  test -s "$dataset/split_manifest.json"
  train_paths+=("$dataset/train_25.zarr")
  validation_paths+=("$dataset/val_50.zarr")
done
train_csv="$(IFS=,; echo "${train_paths[*]}")"
validation_csv="$(IFS=,; echo "${validation_paths[*]}")"
source="$root/outputs/fetch_fixed_fanta_train50_fresh_from_epoch5_v4/checkpoints/latest.ckpt"
test -s "$source"
output="$root/outputs/fetch_fixed_multi4_warm100_v2"
python "$root/validate_all_item_data.py" --output "$root/data/multi4_training_manifest.json"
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
  'task.name=pick_to_basket_multi4_fixed_fetch' \
  "task.dataset_paths=[$train_csv]" \
  'task.dataset._target_=multi_item_train_val_dataset.MultiItemTrainValDataset' \
  "+task.dataset.validation_zarr_paths=[$validation_csv]" \
  'task.dataset.val_ratio=0' \
  '_target_=final_checkpoint_workspace.FinalWarmStartWorkspace' \
  "+fanta_init_checkpoint=$source" \
  "hydra.run.dir=$output" \
  'logging.project=dexgraspvla_fetch_multi_item' \
  'logging.group=multi4_warm_fanta_frozen_dino' \
  'logging.name=fetch_fixed_multi4_warm100_v2' \
  'training.num_epochs=125' \
  'training.resume=true' \
  'checkpoint.topk.k=1' \
  'training.gradient_accumulate_every=8' \
  'training.rollout_every=1000' \
  'dataloader.batch_size=2' \
  'training.val_every=10' \
  'training.checkpoint_every=5' \
  'training.sample_every=125' \
  'dataloader.num_workers=2' \
  'val_dataloader.num_workers=1'
