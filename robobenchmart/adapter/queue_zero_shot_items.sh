#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rbm="${ROBOBENCHMART_ROOT:-$HOME/robot/RoboBenchMart}"
checkpoint="$root/outputs/fetch_fixed_fanta_train50_fresh_from_epoch5_v4/checkpoints/latest.ckpt"
results="$root/evaluations/zero_shot_fanta50_multigroup"
gpu="${FETCH_EVAL_GPU:-1}"
existing_pid="${EXISTING_NIVEA_PID:-}"

if [[ -n "$existing_pid" ]]; then
  while kill -0 "$existing_pid" 2>/dev/null; do
    sleep 30
  done
fi

run_item() {
  local item="$1" env_id="$2" scene="$3" seeds="$4" prompt="$5" no_debug="$6"
  local output="$results/${item}_50"
  mkdir -p "$output"
  local count=0
  for attempt in 1 2 3; do
    count="$(wc -l < "$output/results_auto.jsonl" 2>/dev/null || echo 0)"
    if (( count >= 50 )); then
      printf '%s complete: %s/50\n' "$item" "$count"
      return 0
    fi
    printf '%s attempt=%s previous_results=%s\n' "$item" "$attempt" "$count"
    env FETCH_EVAL_ENV_ID="$env_id" FETCH_EVAL_SCENE_DIR="$scene" \
      FETCH_EVAL_SEEDS_JSON="$seeds" FETCH_TASK_PROMPT="$prompt" \
      FETCH_EVAL_NO_DEBUG_SEED="$no_debug" \
      bash "$root/run_fetch_eval.sh" auto 50 "$gpu" "$checkpoint" "$output" \
      >> "$results/${item}_50.runner.log" 2>&1 || true
    sleep 5
  done
  count="$(wc -l < "$output/results_auto.jsonl" 2>/dev/null || echo 0)"
  if (( count < 50 )); then
    printf '%s incomplete after retries: %s/50\n' "$item" "$count" >&2
    return 1
  fi
}

mkdir -p "$results"
run_item nivea PickToBasketContNiveaEnv "$rbm/demo_envs/pick_to_basket" \
  "$rbm/demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_nivea_248traj_4workers.json" \
  'Pick up the Nivea Body Milk bottle from the shelf and place it in the basket.' 0
run_item stars PickToBasketContStarsEnv "$rbm/demo_envs/pick_to_basket" \
  "$rbm/demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_stars_248traj_4workers.json" \
  'Pick up the Nestle Honey Stars cereal box from the shelf and place it in the basket.' 0
run_item nestle PickToBasketContNestleEnv "$rbm/demo_envs/test_unseen_items_pick_to_basket" \
  "$root/data/ood_8scenes_248seeds.json" \
  'Pick up the Nestle Fitness Chocolate Cereals box from the shelf and place it in the basket.' 1
run_item slam PickToBasketContSlamEnv "$rbm/demo_envs/test_unseen_items_pick_to_basket" \
  "$root/data/ood_8scenes_248seeds.json" \
  'Pick up the SLAM luncheon meat can from the shelf and place it in the basket.' 1
