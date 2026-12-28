#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dex="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
exec 9>"$root/data/after_contact_collection.lock"
flock -n 9 || { echo "Another experiment queue is active" >&2; exit 1; }
if pgrep -f '[t]rain.py.*fetch_fixed_multi5_' >/dev/null; then
  echo "Existing five-item trainer found; refusing duplicate launch" >&2
  exit 1
fi
available=$(df -PB1 "$root" | awk 'NR==2 {print $4}')
(( available >= 32*1024*1024*1024 )) || exit 1
python3 "$root/validate_all_item_data.py" --output "$root/data/multi5_training_manifest.json"
stamp="$(date +%Y%m%d_%H%M%S)_$$"
declare -a trainers=()
for variant in scratch warm; do
  output="$root/outputs/fetch_fixed_multi5_${variant}150_v1"
  test -s "$output/.hydra/config.yaml"
  cmp "$root/data/multi5_training_manifest.json" "$output/training_data_manifest.json"
  if [[ -s "$output/training_complete.json" ]]; then continue; fi
  gpu=1
  [[ "$variant" != warm ]] || gpu=0
  cp "$output/.hydra/config.yaml" "$output/.hydra/config.before_recovery_$stamp.yaml"
  # Keep interrupted records separate from the resumed epoch-boundary log.
  if [[ -f "$output/logs.json.txt" ]]; then
    mv "$output/logs.json.txt" "$output/logs.before_recovery_$stamp.json.txt"
  fi
  resume=()
  source="$output/checkpoints/latest.ckpt"
  if [[ -s "$source" ]]; then
    resume=("++training.resume_checkpoint_path='$source'")
    echo "$(date -Is) $variant: restore model, optimizer and scheduler from $source"
  else
    echo "$(date -Is) $variant: no saved checkpoint; repeat initialization from original configuration"
  fi
  (
    cd "$dex"
    exec env CUDA_VISIBLE_DEVICES="$gpu" XFORMERS_DISABLED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" \
      conda run --no-capture-output -n dexgraspvla python -u train.py \
      --config-path "$output/.hydra" --config-name config "hydra.run.dir=$output" \
      training.resume=true training.checkpoint_every=1 checkpoint.topk.k=1 \
      "${resume[@]}"
  ) > "$root/outputs/multi5_${variant}_recovery_$stamp.log" 2>&1 9>&- &
  trainers+=("$!")
  echo "$(date -Is) $variant GPU$gpu PID ${trainers[-1]} log=$root/outputs/multi5_${variant}_recovery_$stamp.log"
done
status=0
for pid in "${trainers[@]}"; do wait "$pid" || status=1; done
(( status == 0 )) || { echo "Training failed; inspect recovery logs" >&2; exit 1; }
for variant in scratch warm; do
  output="$root/outputs/fetch_fixed_multi5_${variant}150_v1"
  test -s "$output/training_complete.json"
  test -s "$output/checkpoints/final.ckpt"
done
cmp "$root/outputs/fetch_fixed_multi5_scratch150_v1/training_data_manifest.json" \
    "$root/outputs/fetch_fixed_multi5_warm150_v1/training_data_manifest.json"
echo "$(date -Is) Both runs complete; starting gated evaluation"
bash "$root/evaluate_full_item_models_20261020.sh" 9>&-
