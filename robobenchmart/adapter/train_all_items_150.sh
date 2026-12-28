#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 2 && "$2" =~ ^[0-9]+$ ]] || exit 2
variant="$1"; gpu="$2"
case "$variant" in scratch|warm) ;; *) exit 2 ;; esac
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dex="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
manifest="$root/data/multi5_training_manifest.json"
python "$root/validate_all_item_data.py" --output "$manifest"
available=$(df -PB1 "$root" | awk 'NR==2 {print $4}')
(( available >= 16*1024*1024*1024 )) || { echo "Need 16 GiB free for checkpoint rotation" >&2; exit 1; }
paths=() validation=()
for item in fanta nivea stars nestle slam; do
  if [[ "$item" == fanta ]]; then folder="$root/data/fanta_100"; count=50; else folder="$root/data/${item}_75"; count=25; fi
  paths+=("$folder/train_${count}.zarr")
  validation+=("$folder/val_50.zarr")
done
train_csv="$(IFS=,; echo "${paths[*]}")"
val_csv="$(IFS=,; echo "${validation[*]}")"
output="$root/outputs/fetch_fixed_multi5_${variant}150_v1"
[[ ! -e "$output/.hydra/config.yaml" && ! -e "$output/checkpoints/latest.ckpt" ]] || { echo "Existing run: $output" >&2; exit 1; }
initialization=('_target_=final_checkpoint_workspace.FinalScratchWorkspace' 'policy.start_ckpt_path=null')
if [[ "$variant" == warm ]]; then
  source="$root/outputs/fetch_fixed_fanta_train50_fresh_from_epoch5_v4/checkpoints/latest.ckpt"
  test -s "$source"
  initialization=('_target_=final_checkpoint_workspace.FinalWarmStartWorkspace' "+fanta_init_checkpoint=$source" 'policy.start_ckpt_path=null')
fi
mkdir -p "$output"
cp "$manifest" "$output/training_data_manifest.json"
cd "$dex"
exec env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 XFORMERS_DISABLED=1 \
  PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -n dexgraspvla python -u train.py \
  --config-name train_single_arm_adjust_bottle_workspace task=adjust_bottle_left \
  task.name=pick_to_basket_all5_fixed_fetch "task.dataset_paths=[$train_csv]" \
  task.dataset._target_=multi_item_train_val_dataset.MultiItemTrainValDataset \
  "+task.dataset.validation_zarr_paths=[$val_csv]" task.dataset.val_ratio=0 \
  "${initialization[@]}" "hydra.run.dir=$output" \
  logging.project=dexgraspvla_fetch_multi_item "logging.group=multi5_${variant}_frozen_pretrained_dino" \
  "logging.name=fetch_fixed_multi5_${variant}150_v1" training.seed=42 \
  training.num_epochs=125 training.resume=true checkpoint.topk.k=1 \
  training.gradient_accumulate_every=8 training.val_every=10 training.checkpoint_every=5 \
  training.rollout_every=1000 training.sample_every=125 \
  dataloader.batch_size=2 dataloader.num_workers=2 val_dataloader.num_workers=1
