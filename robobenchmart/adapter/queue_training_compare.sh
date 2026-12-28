#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rbm="${ROBOBENCHMART_ROOT:-$HOME/robot/RoboBenchMart}"
results="$root/evaluations/multi_item_comparison"
fanta="$root/outputs/fetch_fixed_fanta_train50_fresh_from_epoch5_v4/checkpoints/latest.ckpt"
gpu="${FETCH_TRAIN_GPU:-1}"
mkdir -p "$results"

while pgrep -f '[b]ash ./queue_item_collection.sh' >/dev/null; do
  sleep 30
done
while pgrep -f '[b]ash ./queue_zero_shot_items.sh' >/dev/null; do
  sleep 30
done
for item in nivea stars nestle slam; do
  result_file="$root/evaluations/zero_shot_fanta50_multigroup/${item}_50/results_auto.jsonl"
  if [[ ! -f "$result_file" || "$(wc -l < "$result_file")" -ne 50 ]]; then
    echo "Zero-shot evaluation is incomplete for $item" >&2
    exit 1
  fi
done

for item in nivea stars nestle slam; do
  folder="$root/data/${item}_75"
  for expected in "$folder/train_25.zarr/.zgroup" "$folder/val_50.zarr/.zgroup" "$folder/split_manifest.json"; do
    if [[ ! -s "$expected" ]]; then
      echo "Missing complete replay-verified dataset: $expected" >&2
      exit 1
    fi
  done
done

eval_item() {
  local item="$1" checkpoint="$2" variant="$3"
  local env_id scene seeds prompt no_debug
  case "$item" in
    nivea)
      env_id=PickToBasketContNiveaEnv
      scene="$rbm/demo_envs/pick_to_basket_validation"
      seeds="$rbm/demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_nivea_248traj_4workers.json"
      prompt='Pick up the Nivea Body Milk bottle from the shelf and place it in the basket.'
      no_debug=0 ;;
    stars)
      env_id=PickToBasketContStarsEnv
      scene="$rbm/demo_envs/pick_to_basket_validation"
      seeds="$rbm/demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_stars_248traj_4workers.json"
      prompt='Pick up the Nestle Honey Stars cereal box from the shelf and place it in the basket.'
      no_debug=0 ;;
    nestle)
      env_id=PickToBasketContNestleEnv
      scene="$rbm/demo_envs/test_unseen_items_pick_to_basket_validation"
      seeds="$root/data/ood_8scenes_248seeds.json"
      prompt='Pick up the Nestle Fitness Chocolate Cereals box from the shelf and place it in the basket.'
      no_debug=1 ;;
    slam)
      env_id=PickToBasketContSlamEnv
      scene="$rbm/demo_envs/test_unseen_items_pick_to_basket_validation"
      seeds="$root/data/ood_8scenes_248seeds.json"
      prompt='Pick up the SLAM luncheon meat can from the shelf and place it in the basket.'
      no_debug=1 ;;
    fanta)
      env_id=PickToBasketContFantaEnv
      scene="$rbm/demo_envs/pick_to_basket"
      seeds="$scene/demos/motionplanning/pick_to_basket_fanta_248traj_4workers.json"
      prompt='Pick up the Fanta Sabor Naranja 2L bottle from the shelf and place it in the basket.'
      no_debug=0 ;;
    *) return 2 ;;
  esac
  local output="$results/${variant}_${item}_50"
  local manifest=()
  if [[ "$item" != fanta ]]; then
    manifest+=("$root/data/${item}_75/split_manifest.json")
  fi
  env FETCH_EVAL_ENV_ID="$env_id" FETCH_EVAL_SCENE_DIR="$scene" \
    FETCH_EVAL_SEEDS_JSON="$seeds" FETCH_TASK_PROMPT="$prompt" \
    FETCH_EVAL_NO_DEBUG_SEED="$no_debug" \
    bash "$root/run_fetch_eval.sh" auto 50 "$gpu" "$checkpoint" "$output" "${manifest[@]}" \
    >> "$results/${variant}_${item}.runner.log" 2>&1
  local count
  count="$(wc -l < "$output/results_auto.jsonl")"
  if (( count != 50 )); then
    echo "$variant $item produced only $count/50 evaluations" >&2
    return 1
  fi
}

for item in nivea stars nestle slam; do
  eval_item "$item" "$fanta" original
done

for item in nivea stars nestle slam; do
  checkpoint="$root/outputs/fetch_fixed_${item}_finetune25/checkpoints/latest.ckpt"
  complete="$root/outputs/fetch_fixed_${item}_finetune25/training_complete.flag"
  if [[ ! -f "$complete" ]]; then
    bash "$root/train_item_25.sh" "$item" "$gpu" \
      >> "$results/${item}_finetune.train.log" 2>&1
    test -s "$checkpoint"
    touch "$complete"
  fi
  test -s "$checkpoint"
  eval_item "$item" "$checkpoint" finetuned
  eval_item fanta "$checkpoint" "finetuned_${item}"
done

multi_warm="$root/outputs/fetch_fixed_multi4_warm100/checkpoints/latest.ckpt"
multi_warm_complete="$root/outputs/fetch_fixed_multi4_warm100/training_complete.flag"
if [[ ! -f "$multi_warm_complete" ]]; then
  bash "$root/train_multi_100_warm.sh" "$gpu" \
    >> "$results/multi4_warm.train.log" 2>&1
  test -s "$multi_warm"
  touch "$multi_warm_complete"
fi
test -s "$multi_warm"
for item in nivea stars nestle slam fanta; do
  eval_item "$item" "$multi_warm" multi4_warm
done

multi="$root/outputs/fetch_fixed_multi4_scratch100/checkpoints/latest.ckpt"
multi_complete="$root/outputs/fetch_fixed_multi4_scratch100/training_complete.flag"
if [[ ! -f "$multi_complete" ]]; then
  bash "$root/train_multi_100_scratch.sh" "$gpu" \
    >> "$results/multi4_scratch.train.log" 2>&1
  test -s "$multi"
  touch "$multi_complete"
fi
test -s "$multi"
for item in nivea stars nestle slam fanta; do
  eval_item "$item" "$multi" multi4_scratch
done
