#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 1 && "$1" =~ ^[0-9]+$ ]] || exit 2
eval_pid="$1"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec 9>"$root/data/continue_20261020.lock"
flock -n 9 || { echo "Continuation queue is already running" >&2; exit 1; }
while kill -0 "$eval_pid" 2>/dev/null; do sleep 30; done
echo "$(date -Is) Fine-tuned evaluation process finished; resuming multi-item training"
bash "$root/resume_multi2_20261020.sh" >> "$root/outputs/multi2_resume_20261020.log" 2>&1
test -s "$root/outputs/fetch_fixed_multi2_scratch50_v1/training_complete.json"
echo "$(date -Is) Multi-item model complete; continuing all fixed-seed evaluations"
env FETCH_EVAL_PHASE=all bash "$root/evaluate_two_items_20261019.sh" \
  "$root/outputs/fetch_fixed_nestle_finetune25_from_epoch45_v2" \
  "$root/outputs/fetch_fixed_stars_finetune25_v2" \
  "$root/outputs/fetch_fixed_multi2_scratch50_v1"
