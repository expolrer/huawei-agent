#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ! "$1" =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 <gpu-id> <replay-verified-dataset.zarr>" >&2
  exit 2
fi

gpu="$1"
dataset="$(realpath "$2")"
adapter="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dex_root="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
output="$adapter/outputs/fetch_fixed_fanta_v1"

if [[ ! -d "$dataset" || ! -f "$dataset/.zgroup" ]]; then
  echo "Missing Zarr training dataset: $dataset" >&2
  exit 1
fi
if [[ -e "$output/.hydra/config.yaml" || -e "$output/checkpoints/latest.ckpt" ]]; then
  echo "Existing training run, refusing to overwrite: $output" >&2
  exit 1
fi
summary="${dataset%.zarr}.summary.json"
if [[ ! -f "$summary" ]]; then
  echo "Missing dataset verification summary: $summary" >&2
  exit 1
fi

mkdir -p "$output"
cd "$dex_root"
exec env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  conda run --no-capture-output -n dexgraspvla python -u train.py \
  --config-name train_single_arm_adjust_bottle_workspace \
  "task=adjust_bottle_left" \
  "task.name=pick_to_basket_fanta_fixed_fetch" \
  "task.dataset_paths=[$dataset]" \
  "hydra.run.dir=$output" \
  "logging.project=dexgraspvla_fetch_fixed_fanta" \
  "logging.group=fetch_fixed_fanta" \
  "logging.name=fetch_fixed_fanta_v1" \
  "training.num_epochs=125" \
  "dataloader.num_workers=3" \
  "val_dataloader.num_workers=1"
