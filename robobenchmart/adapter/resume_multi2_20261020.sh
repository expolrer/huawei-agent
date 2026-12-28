#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dex="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
output="$root/outputs/fetch_fixed_multi2_scratch50_v1"
source="$output/checkpoints/epoch=0015-train_loss=0.0237.ckpt"
exec 8>"$root/data/multi2_training.lock"
flock -n 8 || { echo "Multi-item training already running" >&2; exit 1; }
if [[ -s "$output/training_complete.json" ]]; then exit 0; fi
if pgrep -f '[t]rain.py.*fetch_fixed_multi2_scratch50_v1' >/dev/null; then
  echo "An existing multi-item trainer must be inspected first" >&2
  exit 1
fi
test -s "$source"
available_kb="$(df -Pk "$output" | awk 'END {print $4}')"
(( available_kb > 20 * 1024 * 1024 )) || { echo "Less than 20 GiB available for training" >&2; exit 1; }
cp --update=none "$output/.hydra/config.yaml" "$output/.hydra/config.before_resume_20261020.yaml"
cd "$dex"
exec env CUDA_VISIBLE_DEVICES=1 XFORMERS_DISABLED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -n dexgraspvla python -u train.py \
  --config-path "$output/.hydra" --config-name config \
  "hydra.run.dir=$output" \
  "++training.resume_checkpoint_path='$source'" \
  'training.num_epochs=100' 'training.resume=true' \
  'training.checkpoint_every=1' 'checkpoint.topk.k=1' \
  'logging.name=fetch_fixed_multi2_scratch50_resume_epoch15'
