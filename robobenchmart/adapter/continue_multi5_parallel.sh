#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 1 && "$1" =~ ^[0-9]+$ ]] || exit 2
scratch_pid="$1"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec 9>"$root/data/after_contact_collection.lock"
flock -n 9 || { echo "Another continuation owns the queue" >&2; exit 1; }
scratch="$root/outputs/fetch_fixed_multi5_scratch150_v1"
warm="$root/outputs/fetch_fixed_multi5_warm150_v1"
test -s "$scratch/training_data_manifest.json"
cmd=$(ps -p "$scratch_pid" -o args=)
[[ "$cmd" == *train.py* && "$cmd" == *fetch_fixed_multi5_scratch150_v1* ]] || exit 1
start_time() { awk '{print $22}' "/proc/$1/stat"; }
running() {
  [[ -r "/proc/$1/stat" ]] || return 1
  [[ "$(awk '{print $3}' "/proc/$1/stat")" != Z ]] || return 1
  [[ "$(start_time "$1")" == "$2" ]]
}
scratch_start=$(start_time "$scratch_pid")
echo "$(date -Is) Preserving scratch training PID $scratch_pid on GPU1"
python3 "$root/validate_all_item_data.py" --output "$root/data/multi5_training_manifest.json"
cmp "$root/data/multi5_training_manifest.json" "$scratch/training_data_manifest.json"
available=$(df -PB1 "$root" | awk 'NR==2 {print $4}')
(( available >= 32*1024*1024*1024 )) || { echo "Need 32 GiB for two runs" >&2; exit 1; }
[[ ! -e "$warm/.hydra/config.yaml" && ! -e "$warm/checkpoints/latest.ckpt" ]] || {
  echo "Warm run already exists; inspect before restarting" >&2; exit 1;
}
bash "$root/train_all_items_150.sh" warm 0 > "$root/outputs/multi5_warm_contact_collection.log" 2>&1 9>&- &
warm_pid=$!
warm_start=$(start_time "$warm_pid")
echo "$(date -Is) Started warm training PID $warm_pid on GPU0"
while running "$scratch_pid" "$scratch_start" || running "$warm_pid" "$warm_start"; do
  sleep 20 9>&-
done
wait "$warm_pid" || { echo "Warm training exited unsuccessfully" >&2; exit 1; }
for output in "$scratch" "$warm"; do
  test -s "$output/training_complete.json"
  test -s "$output/checkpoints/final.ckpt"
done
cmp "$scratch/training_data_manifest.json" "$warm/training_data_manifest.json"
echo "$(date -Is) Both training runs complete; starting gated evaluation"
bash "$root/evaluate_full_item_models_20261020.sh" 9>&-
echo "$(date -Is) Evaluation queue complete"
