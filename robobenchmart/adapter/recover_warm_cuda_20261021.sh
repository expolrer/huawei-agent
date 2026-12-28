#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 1 && "$1" =~ ^[0-9]+$ ]] || exit 2
scratch_pid="$1"
scratch_start=$(awk '{print $22}' "/proc/$scratch_pid/stat")
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec 9>"$root/data/after_contact_collection.lock"
flock -n 9 || exit 1
scratch="$root/outputs/fetch_fixed_multi5_scratch150_v1"
warm="$root/outputs/fetch_fixed_multi5_warm150_v1"
[[ "$(ps -p "$scratch_pid" -o args=)" == *fetch_fixed_multi5_scratch150_v1* ]] || exit 1
if pgrep -f '[p]ython.*(train.py|conservative_cuda_training.py).*fetch_fixed_multi5_warm150_v1' >/dev/null; then
  echo "Warm training already active" >&2; exit 1
fi
[[ ! -e "$warm/checkpoints/latest.ckpt" ]] || { echo "Inspect existing warm checkpoint first" >&2; exit 1; }
cmp "$scratch/training_data_manifest.json" "$warm/training_data_manifest.json"
stamp="$(date +%Y%m%d_%H%M%S)_$$"
export CUDA_VISIBLE_DEVICES=0 CUDA_LAUNCH_BLOCKING=1 XFORMERS_DISABLED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$root:$HOME/robot/dexgraspvla${PYTHONPATH:+:$PYTHONPATH}"
conda run --no-capture-output -n dexgraspvla python -u "$root/probe_warm_validation.py" \
  --batches 256 --output "$root/outputs/warm_validation_probe_$stamp.json" \
  > "$root/outputs/warm_validation_probe_$stamp.log" 2>&1 9>&-
cp "$warm/.hydra/config.yaml" "$warm/.hydra/config.before_cuda_repair_$stamp.yaml"
if [[ -f "$warm/logs.json.txt" ]]; then mv "$warm/logs.json.txt" "$warm/logs.before_cuda_repair_$stamp.json.txt"; fi
echo "$(date -Is) Short validation passed; starting warm training on GPU0"
conda run --no-capture-output -n dexgraspvla python -u "$root/conservative_cuda_training.py" \
  --config-path "$warm/.hydra" --config-name config "hydra.run.dir=$warm" \
  training.resume=true training.checkpoint_every=1 checkpoint.topk.k=1 \
  > "$root/outputs/multi5_warm_cuda_repair_$stamp.log" 2>&1 9>&-
while [[ -r "/proc/$scratch_pid/stat" ]] && \
      [[ "$(awk '{print $22}' "/proc/$scratch_pid/stat")" == "$scratch_start" ]] && \
      [[ "$(awk '{print $3}' "/proc/$scratch_pid/stat")" != Z ]]; do sleep 20 9>&-; done
for run in "$scratch" "$warm"; do
  test -s "$run/training_complete.json"
  test -s "$run/checkpoints/final.ckpt"
done
unset CUDA_VISIBLE_DEVICES CUDA_LAUNCH_BLOCKING
bash "$root/evaluate_full_item_models_20261020.sh" 9>&-
