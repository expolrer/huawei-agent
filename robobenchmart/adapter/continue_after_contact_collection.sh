#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 2 ]] || exit 2
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec 9>"$root/data/after_contact_collection.lock"
flock -n 9 || exit 1
for pid in "$@"; do
  while kill -0 "$pid" 2>/dev/null; do sleep 20 9>&-; done
done
python3 "$root/validate_all_item_data.py" --output "$root/data/multi5_training_manifest.json"
"$HOME/robot/RoboBenchMart/.venv/bin/python" "$root/prepare_fanta_validation_setup.py"
available=$(df -PB1 "$root" | awk 'NR==2 {print $4}')
parallel=true
if (( available < 32*1024*1024*1024 )); then parallel=false; fi
for variant in scratch warm; do
  output="$root/outputs/fetch_fixed_multi5_${variant}150_v1"
  if [[ -s "$output/training_complete.json" ]]; then continue; fi
  gpu=1
  if [[ "$variant" == warm ]]; then gpu=0; fi
  bash "$root/train_all_items_150.sh" "$variant" "$gpu" > "$root/outputs/multi5_${variant}_contact_collection.log" 2>&1 9>&- &
  pid=$!
  if [[ "$parallel" == false ]]; then
    wait "$pid"
  elif [[ "$variant" == scratch ]]; then scratch_pid=$pid; else warm_pid=$pid; fi
done
status=0
if [[ -n "${scratch_pid:-}" ]]; then wait "$scratch_pid" || status=1; fi
if [[ -n "${warm_pid:-}" ]]; then wait "$warm_pid" || status=1; fi
(( status == 0 )) || exit 1
for variant in scratch warm; do test -s "$root/outputs/fetch_fixed_multi5_${variant}150_v1/training_complete.json"; done
cmp "$root/outputs/fetch_fixed_multi5_scratch150_v1/training_data_manifest.json" \
    "$root/outputs/fetch_fixed_multi5_warm150_v1/training_data_manifest.json"
bash "$root/evaluate_full_item_models_20261020.sh" 9>&-
