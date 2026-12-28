#!/usr/bin/env bash
set -euo pipefail

[[ $# -eq 3 ]] || exit 2
nestle="$1"
stars="$2"
multi="$3"
phase="${FETCH_EVAL_PHASE:-all}"
case "$phase" in all|fine|scratch) ;; *) exit 2 ;; esac
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rbm="${ROBOBENCHMART_ROOT:-$HOME/robot/RoboBenchMart}"
dex="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
results="$root/evaluations/two_items_matched_setup_20261020"
if [[ "$phase" != fine ]]; then
  export FETCH_POLICY_DETERMINISTIC_ACTIONS=1
  results="$root/evaluations/two_items_seeded_20261020"
fi
mkdir -p "$results"
fanta="$root/outputs/fetch_fixed_fanta_train50_fresh_from_epoch5_v4/checkpoints/latest.ckpt"
qwen_pid=""
cleanup() {
  if [[ -n "$qwen_pid" ]]; then
    kill -- "-$qwen_pid" 2>/dev/null || true
    wait "$qwen_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
if ! curl --fail --silent --max-time 3 http://127.0.0.1:18001/v1/models | grep -q Qwen3-VL-4B-Instruct; then
  setsid bash "$dex/scripts/start_qwen3vl4b_planner.sh" 0 18001 \
    >> "$results/qwen.log" 2>&1 < /dev/null &
  qwen_pid=$!
  ready=false
  for attempt in $(seq 1 180); do
    kill -0 "$qwen_pid" 2>/dev/null || { tail -n 30 "$results/qwen.log" >&2; exit 1; }
    if curl --fail --silent --max-time 3 http://127.0.0.1:18001/v1/models | grep -q Qwen3-VL-4B-Instruct; then
      ready=true
      break
    fi
    sleep 2
  done
  [[ "$ready" == true ]] || { echo "Qwen startup timed out" >&2; exit 1; }
fi

evaluate() {
  local item="$1" checkpoint="$2" variant="$3" mode="$4"
  local scene seeds env_id prompt no_debug
  local manifest=()
  case "$item" in
    stars)
      scene="$rbm/demo_envs/pick_to_basket_validation"
      seeds="$rbm/demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_stars_248traj_4workers.json"
      env_id=PickToBasketContStarsEnv
      prompt='Pick up the Nestle Honey Stars cereal box from the shelf and place it in the basket.'
      no_debug=0 ;;
    nestle)
      scene="$rbm/demo_envs/test_unseen_items_pick_to_basket_validation"
      seeds="$root/data/ood_8scenes_248seeds.json"
      env_id=PickToBasketContNestleEnv
      prompt='Pick up the Nestle Fitness Chocolate Cereals box from the shelf and place it in the basket.'
      no_debug=1 ;;
    fanta)
      scene="$rbm/demo_envs/pick_to_basket"
      seeds="$scene/demos/motionplanning/pick_to_basket_fanta_248traj_4workers.json"
      env_id=PickToBasketContFantaEnv
      prompt='Pick up the Fanta Sabor Naranja 2L bottle from the shelf and place it in the basket.'
      no_debug=0 ;;
    *) return 2 ;;
  esac
  if [[ "$item" != fanta ]]; then
    manifest+=("$root/data/${item}_75/split_manifest.json")
  fi
  echo "$(date -Is) evaluation $variant $item $mode"
  env FETCH_EVAL_ENV_ID="$env_id" FETCH_EVAL_SCENE_DIR="$scene" \
    FETCH_EVAL_SEEDS_JSON="$seeds" FETCH_TASK_PROMPT="$prompt" \
    FETCH_EVAL_NO_DEBUG_SEED="$no_debug" \
    bash "$root/run_fetch_eval.sh" "$mode" 50 1 "$checkpoint" \
    "$results/${variant}_${item}_${mode}50" "${manifest[@]}" \
    >> "$results/${variant}_${item}_${mode}.log" 2>&1
}

paired_summary() {
  local item="$1" variant="$2" checkpoint="$3" task
  if [[ "$item" == nestle ]]; then task=PickToBasketContNestleEnv; else task=PickToBasketContStarsEnv; fi
  python3 "$root/summarize_eval.py" --task "$task" --checkpoint "$checkpoint" \
    --auto "$results/${variant}_${item}_auto50" \
    --oracle "$results/${variant}_${item}_oracle50" \
    --output "$results/${variant}_${item}_summary.json"
}
if [[ "$phase" != scratch ]]; then
  for item in nestle stars; do
    if [[ "$item" == nestle ]]; then checkpoint="$nestle"; else checkpoint="$stars"; fi
    for mode in auto oracle; do
      evaluate "$item" "$checkpoint/checkpoints/final.ckpt" finetuned "$mode"
    done
    paired_summary "$item" finetuned "$checkpoint/checkpoints/final.ckpt"
  done
  for item in nestle stars; do
    evaluate "$item" "$fanta" frozen_fanta auto
    if [[ "$item" == nestle ]]; then checkpoint="$nestle"; else checkpoint="$stars"; fi
    evaluate fanta "$checkpoint/checkpoints/final.ckpt" "finetuned_${item}" auto
  done
fi
if [[ "$phase" != fine ]]; then
  for item in nestle stars; do
    for mode in auto oracle; do
      evaluate "$item" "$multi/checkpoints/final.ckpt" scratch2 "$mode"
    done
    paired_summary "$item" scratch2 "$multi/checkpoints/final.ckpt"
  done
  evaluate fanta "$multi/checkpoints/final.ckpt" scratch2 auto
fi
echo "$(date -Is) Two-item evaluation phase $phase completed"
