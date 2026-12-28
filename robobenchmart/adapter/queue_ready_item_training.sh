#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rbm="${ROBOBENCHMART_ROOT:-$HOME/robot/RoboBenchMart}"
gpu="${FETCH_TRAIN_GPU:-1}"
cd "$root"
exec 9>"$root/data/ready_item_training.lock"
flock -n 9 || { echo "Ready-item training queue is already running" >&2; exit 1; }

wait_for_collection() {
  local item="$1" split="$2" directory progress
  if [[ "$split" == train ]]; then
    directory="$root/data/${item}_75/train_disjoint"
  else
    directory="$root/data/${item}_75/val_validation_scene"
  fi
  progress="$directory/progress.json"
  while true; do
    if [[ -s "$progress" ]] && grep -q '"complete": true' "$progress"; then
      echo "$(date -Is) $item $split complete"
      return
    fi
    if [[ -s "$progress" ]] && grep -q '"candidates_exhausted": true' "$progress"; then
      echo "$(date -Is) $item $split exhausted before reaching its target" >&2
      return 1
    fi
    sleep 30
  done
}

wait_for_pilot_gpu() {
  while pgrep -f '[t]rain.py.*pilot_multi2_5each_warm_v1' >/dev/null; do
    sleep 30
  done
}

assemble_item() {
  local item="$1" env_id scene manifest
  if [[ "$item" == stars ]]; then
    env_id=PickToBasketContStarsEnv
    scene=pick_to_basket
    manifest="$rbm/demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_stars_248traj_4workers.json"
  else
    env_id=PickToBasketContNestleEnv
    scene=test_unseen_items_pick_to_basket
    manifest="$root/data/ood_8scenes_248seeds.json"
  fi
  "$rbm/.venv/bin/python" assemble_item_75.py \
    --env-id "$env_id" \
    --train-dir "$root/data/${item}_75/train_disjoint" \
    --validation-dir "$root/data/${item}_75/val_validation_scene" \
    --official-seeds-json "$manifest" \
    --train-scene-dir "$rbm/demo_envs/${scene}_train" \
    --validation-scene-dir "$rbm/demo_envs/${scene}_validation" \
    --output "$root/data/${item}_75"
}

for item in nestle stars; do
  wait_for_collection "$item" train
  wait_for_collection "$item" val
  echo "$(date -Is) assembling $item 25/50 dataset"
  assemble_item "$item"
  wait_for_pilot_gpu
  echo "$(date -Is) starting $item formal fine-tuning on GPU $gpu"
  bash "$root/train_item_25.sh" "$item" "$gpu" \
    > "$root/outputs/${item}_formal25.queue.log" 2>&1
  test -s "$root/outputs/fetch_fixed_${item}_finetune25/checkpoints/latest.ckpt"
  echo "$(date -Is) $item fine-tuning completed"
done

echo "$(date -Is) starting partial two-item scratch training on GPU $gpu"
bash "$root/train_multi2_50_scratch.sh" "$gpu" \
  > "$root/outputs/multi2_scratch50.queue.log" 2>&1
test -s "$root/outputs/fetch_fixed_multi2_scratch50_v1/checkpoints/latest.ckpt"
echo "$(date -Is) partial two-item scratch training completed"
