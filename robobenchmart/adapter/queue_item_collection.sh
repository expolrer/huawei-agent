#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rbm="${ROBOBENCHMART_ROOT:-$HOME/robot/RoboBenchMart}"
python="$rbm/.venv/bin/python"
gpu="${FETCH_COLLECTION_GPU:-1}"
results="$root/evaluations/zero_shot_fanta50_multigroup"
log="$root/data/multi_item_collection.log"
mkdir -p "$root/data"

if [[ "${FETCH_COLLECTION_PARALLEL_EVAL:-0}" != 1 ]]; then
  while pgrep -f '[b]ash ./queue_zero_shot_items.sh' >/dev/null; do
    sleep 30
  done
  for item in nivea stars nestle slam; do
    count="$(wc -l < "$results/${item}_50/results_auto.jsonl" 2>/dev/null || echo 0)"
    if (( count != 50 )); then
      printf 'Zero-shot %s has %s/50 results; collection will not start\n' "$item" "$count" >&2
      exit 1
    fi
  done
fi

run_item() {
  local item="$1" env_id="$2" train_scene="$3" val_scene="$4" seeds="$5" val_start="$6"
  local folder="$root/data/${item}_75"
  mkdir -p "$folder"
  printf '%s %s train collection started\n' "$(date -Is)" "$item" | tee -a "$log"
  "$python" -u "$root/collect_fanta_split.py" \
    --split train --target 25 --gpu "$gpu" --output "$folder/train" \
    --scene-dir "$train_scene" --official-seeds-json "$seeds" --env-id "$env_id" \
    >> "$log" 2>&1 || true
  printf '%s %s validation collection started\n' "$(date -Is)" "$item" | tee -a "$log"
  "$python" -u "$root/collect_fanta_split.py" \
    --split val --target 50 --gpu "$gpu" --output "$folder/val" \
    --scene-dir "$val_scene" --official-seeds-json "$seeds" --env-id "$env_id" \
    --seed-start "$val_start" --seed-end "$((val_start + 600))" \
    >> "$log" 2>&1 || true
  if [[ -f "$folder/train/progress.json" && -f "$folder/val/progress.json" ]]; then
    "$python" -u "$root/assemble_item_75.py" \
      --env-id "$env_id" --train-dir "$folder/train" \
      --validation-dir "$folder/val" --official-seeds-json "$seeds" \
      --train-scene-dir "$train_scene" --validation-scene-dir "$val_scene" \
      --output "$folder" >> "$log" 2>&1 || true
  fi
  printf '%s %s collection state: ' "$(date -Is)" "$item" | tee -a "$log"
  for split in train val; do
    if [[ -f "$folder/$split/progress.json" ]]; then
      "$python" -c 'import json,sys; p=json.load(open(sys.argv[1])); print("%s=%s/%s" % (p["split"],p["verified_count"],p["target"]), end=" ")' \
        "$folder/$split/progress.json" | tee -a "$log"
    fi
  done
  printf '\n' | tee -a "$log"
}

run_item nivea PickToBasketContNiveaEnv "$rbm/demo_envs/pick_to_basket_train" \
  "$rbm/demo_envs/pick_to_basket_validation" \
  "$rbm/demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_nivea_248traj_4workers.json" 100000
run_item stars PickToBasketContStarsEnv "$rbm/demo_envs/pick_to_basket_train" \
  "$rbm/demo_envs/pick_to_basket_validation" \
  "$rbm/demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_stars_248traj_4workers.json" 110000
run_item nestle PickToBasketContNestleEnv "$rbm/demo_envs/test_unseen_items_pick_to_basket_train" \
  "$rbm/demo_envs/test_unseen_items_pick_to_basket_validation" \
  "$root/data/ood_8scenes_248seeds.json" 230000
run_item slam PickToBasketContSlamEnv "$rbm/demo_envs/test_unseen_items_pick_to_basket_train" \
  "$rbm/demo_envs/test_unseen_items_pick_to_basket_validation" \
  "$root/data/ood_8scenes_248seeds.json" 230000
