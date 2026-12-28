#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rbm="$HOME/robot/RoboBenchMart"
dex="$HOME/robot/dexgraspvla"
export FETCH_POLICY_DETERMINISTIC_ACTIONS=1 FETCH_STRICT_SKU=1 FETCH_EVAL_AUDIT_TARGETS=1
results="$root/evaluations/full5_strict_sku_seeded_20261020"
mkdir -p "$results"
grounding_ready=false
if python3 "$root/validate_grounding_for_eval.py" --results "$root/audits/targets_20261020/strict_sku_probes/results.jsonl" \
  > "$results/grounding_readiness.log" 2>&1; then
  grounding_ready=true
else
  echo "Automatic-mask evaluation blocked by grounding validation; oracle diagnostic runs remain enabled."
fi
qwen_pid=""
cleanup() { if [[ -n "$qwen_pid" ]]; then kill -- "-$qwen_pid" 2>/dev/null || true; fi; }
trap cleanup EXIT
if [[ "$grounding_ready" == true ]] && ! curl --fail --silent --max-time 3 http://127.0.0.1:18001/v1/models | grep -q Qwen3-VL-4B-Instruct; then
  setsid bash "$dex/scripts/start_qwen3vl4b_planner.sh" 0 18001 > "$results/qwen.log" 2>&1 < /dev/null &
  qwen_pid=$!
  ready=false
  for attempt in $(seq 1 180); do
    kill -0 "$qwen_pid"
    if curl --fail --silent --max-time 3 http://127.0.0.1:18001/v1/models | grep -q Qwen3-VL-4B-Instruct; then ready=true; break; fi
    sleep 2
  done
  [[ "$ready" == true ]]
fi
for variant in frozen_fanta scratch warm; do
  if [[ "$variant" == frozen_fanta ]]; then
    checkpoint="$root/outputs/fetch_fixed_fanta_train50_fresh_from_epoch5_v4/checkpoints/latest.ckpt"
  else
    checkpoint="$root/outputs/fetch_fixed_multi5_${variant}150_v1/checkpoints/final.ckpt"
    test -s "$root/outputs/fetch_fixed_multi5_${variant}150_v1/training_complete.json"
  fi
  for item in nivea stars nestle slam fanta; do
    no_debug=0
    scene="$rbm/demo_envs/pick_to_basket_validation"
    seeds="$rbm/demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_${item}_248traj_4workers.json"
    manifest=("$root/data/${item}_75/split_manifest.json")
    case "$item" in
      nivea) env_id=PickToBasketContNiveaEnv; product='Nivea Body Milk bottle' ;;
      stars) env_id=PickToBasketContStarsEnv; product='Nestle Honey Stars cereal box' ;;
      nestle) env_id=PickToBasketContNestleEnv; product='Nestle Fitness Chocolate Cereals box' ;;
      slam) env_id=PickToBasketContSlamEnv; product='SLAM luncheon meat can' ;;
      fanta) env_id=PickToBasketContFantaEnv; product='Fanta Sabor Naranja 2L bottle'; scene="$rbm/demo_envs/pick_to_basket"; manifest=("$root/data/fanta_100/validation_preparation_v2/split_manifest.json") ;;
    esac
    if [[ "$item" == nestle || "$item" == slam ]]; then
      no_debug=1; scene="$rbm/demo_envs/test_unseen_items_pick_to_basket_validation"; seeds="$root/data/ood_8scenes_248seeds.json"
    fi
    for mode in auto oracle; do
      if [[ "$mode" == auto && "$grounding_ready" != true ]]; then
        echo "Deferred $variant $item auto: target grounding not validated. Not counted as zero success."
        continue
      fi
      env FETCH_EVAL_ENV_ID="$env_id" FETCH_EVAL_SCENE_DIR="$scene" FETCH_EVAL_SEEDS_JSON="$seeds" \
        FETCH_TASK_PROMPT="Pick up the $product from the shelf and place it in the basket." \
        FETCH_EVAL_NO_DEBUG_SEED="$no_debug" bash "$root/run_fetch_eval.sh" "$mode" 50 1 "$checkpoint" \
        "$results/${variant}_${item}_${mode}50" "${manifest[@]}" > "$results/${variant}_${item}_${mode}.log" 2>&1
    done
    if [[ "$grounding_ready" == true ]]; then
      python3 "$root/summarize_eval.py" --task "$env_id" --checkpoint "$checkpoint" \
        --auto "$results/${variant}_${item}_auto50" --oracle "$results/${variant}_${item}_oracle50" \
        --output "$results/${variant}_${item}_summary.json"
    fi
  done
done
