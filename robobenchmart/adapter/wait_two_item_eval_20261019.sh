#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
nestle="$root/outputs/fetch_fixed_nestle_finetune25_from_epoch45_v2"
stars="$root/outputs/fetch_fixed_stars_finetune25_v2"
multi="$root/outputs/fetch_fixed_multi2_scratch50_v1"
exec 9>"$root/data/two_item_eval.lock"
flock -n 9 || { echo "Evaluation watcher already running" >&2; exit 1; }
while [[ ! -s "$nestle/training_complete.json" || ! -s "$stars/training_complete.json" || ! -s "$multi/training_complete.json" ]]; do
  if ! pgrep -f '[r]ecover_two_items_20261019.sh|[t]rain.py.*fetch_fixed_stars_finetune25_v2' >/dev/null; then
    echo "$(date -Is) Training stopped without all final checkpoints; evaluation blocked" >&2
    exit 1
  fi
  sleep 30
done
exec bash "$root/evaluate_two_items_20261019.sh" "$nestle" "$stars" "$multi"
