#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rbm="$HOME/robot/RoboBenchMart"
dex="$HOME/robot/dexgraspvla"
python="$rbm/.venv/bin/python"
eval_pid="${1:?existing evaluation PID required}"
audit_pid="${2:?existing Nivea audit PID required}"
collection_pid="${3:?existing Nivea collection PID required}"
slam_collection_pid="${4:?existing Slam collection PID required}"
shift 4
exec 9>"$root/data/full_item_experiment_20261020.lock"
flock -n 9 || exit 1
wait_pid() { while kill -0 "$1" 2>/dev/null; do sleep 20; done; }
wait_pid "$audit_pid"
for pid in "$@"; do wait_pid "$pid"; done
for item in stars nestle slam; do
  env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 "$python" -u "$root/audit_zero_shot_targets.py" \
    --item "$item" --output "$root/audits/targets_20261020" \
    > "$root/outputs/audit_targets_${item}.log" 2>&1
done
"$python" "$root/verify_audit_image_identity.py" --root "$root/audits/targets_20261020"
wait_pid "$eval_pid"
echo "$(date -Is) Existing evaluation has finished; auditing SAM/Cutie on GPU1"
env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 "$dex/venvs/dexgraspvla-full/bin/python" -u \
  "$root/audit_initial_masks.py" --root "$root/audits/targets_20261020" \
  > "$root/outputs/audit_initial_masks_20261020.log" 2>&1
"$python" "$root/summarize_target_audit.py" --root "$root/audits/targets_20261020"
wait_pid "$collection_pid"
wait_pid "$slam_collection_pid"
for item in nivea slam; do
  if [[ ! -s "$root/data/${item}_75/split_manifest.json" ]]; then
    echo "$(date -Is) $item has no complete split; trying farther collision-safe preparation stands"
    "$python" -u "$root/search_missing_item_collection.py" --item "$item" --gpu 1 \
      --search-version v4 --standoffs 1.35 1.6 --max-approach-steps 36 \
      > "$root/outputs/collection_${item}_search_v4_20261020.log" 2>&1 || true
  fi
done
"$python" "$root/validate_all_item_data.py" --output "$root/data/multi5_training_manifest.json"
"$python" "$root/prepare_fanta_validation_setup.py"
# Both initializations consume exactly the same immutable split manifests.
cp -n "$root/data/multi5_training_manifest.json" "$root/data/multi5_experiment_snapshot_20261020.json"
for variant in scratch warm; do
  "$python" "$root/validate_all_item_data.py" --output "$root/data/multi5_training_manifest.json"
  if ! cmp -s "$root/data/multi5_training_manifest.json" "$root/data/multi5_experiment_snapshot_20261020.json"; then
    echo "Dataset changed between comparisons; refusing mismatched training" >&2
    exit 1
  fi
  bash "$root/train_all_items_150.sh" "$variant" 1 > "$root/outputs/multi5_${variant}_20261020.log" 2>&1
  test -s "$root/outputs/fetch_fixed_multi5_${variant}150_v1/training_complete.json"
done
bash "$root/evaluate_full_item_models_20261020.sh"
