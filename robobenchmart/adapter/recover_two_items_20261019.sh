#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rbm="${ROBOBENCHMART_ROOT:-$HOME/robot/RoboBenchMart}"
dex="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
cd "$root"
exec 9>"$root/data/recover_two_items.lock"
flock -n 9 || { echo "Recovery queue is already running" >&2; exit 1; }

stars="$root/outputs/fetch_fixed_stars_finetune25"
nestle="$root/outputs/fetch_fixed_nestle_finetune25_from_epoch45_v2"
multi="$root/outputs/fetch_fixed_multi2_scratch50_v1"

stars_lane() {
  "$rbm/.venv/bin/python" -u "$root/assemble_item_75.py" \
    --env-id PickToBasketContStarsEnv \
    --train-dir "$root/data/stars_75/train_disjoint" \
    --validation-dir "$root/data/stars_75/val_validation_scene" \
    --official-seeds-json "$rbm/demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_stars_248traj_4workers.json" \
    --train-scene-dir "$rbm/demo_envs/pick_to_basket_train" \
    --validation-scene-dir "$rbm/demo_envs/pick_to_basket_validation" \
    --output "$root/data/stars_75"
  if [[ ! -s "$stars/training_complete.json" ]]; then
    bash "$root/train_item_25.sh" stars 0 >> "$root/outputs/stars_formal25.recovery.log" 2>&1
  fi
  test -s "$stars/checkpoints/final.ckpt"
  test -s "$stars/training_complete.json"
  echo "$(date -Is) Stars fine-tuning completed"
}

nestle_lane() {
  if [[ ! -s "$nestle/training_complete.json" ]]; then
    test -s "$root/outputs/fetch_fixed_nestle_finetune25/checkpoints/latest.ckpt"
    if [[ -e "$nestle/.hydra/config.yaml" ]]; then
      echo "Existing interrupted continuation needs checkpoint inspection: $nestle" >&2
      return 1
    fi
    (
      cd "$dex"
      env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" \
        conda run --no-capture-output -n dexgraspvla python -u train.py \
        --config-path "$root/outputs/fetch_fixed_nestle_finetune25/.hydra" --config-name config \
        '_target_=final_checkpoint_workspace.FinalWarmStartWorkspace' \
        "fanta_init_checkpoint=$root/outputs/fetch_fixed_nestle_finetune25/checkpoints/latest.ckpt" \
        "hydra.run.dir=$nestle" \
        'logging.name=fetch_fixed_nestle_finetune25_from_epoch45_v2' \
        'training.num_epochs=29' 'training.resume=true' \
        '+completed_source_epochs=46' '+optimizer_restart=true' \
        >> "$root/outputs/nestle_formal25.recovery.log" 2>&1
    )
  fi
  test -s "$nestle/checkpoints/final.ckpt"
  test -s "$nestle/training_complete.json"
  echo "$(date -Is) Nestle continuation completed"
  while [[ ! -s "$root/data/stars_75/split_manifest.json" ]]; do
    if ! kill -0 "$stars_pid" 2>/dev/null; then
      echo "Stars lane stopped before producing its dataset" >&2
      return 1
    fi
    sleep 15
  done
  if [[ ! -s "$multi/training_complete.json" ]]; then
    bash "$root/train_multi2_50_scratch.sh" 1 >> "$root/outputs/multi2_scratch50.recovery.log" 2>&1
  fi
  test -s "$multi/checkpoints/final.ckpt"
  test -s "$multi/training_complete.json"
  echo "$(date -Is) Two-item scratch training completed"
}

stars_lane &
stars_pid=$!
nestle_lane &
nestle_pid=$!
status=0
wait "$stars_pid" || status=1
wait "$nestle_pid" || status=1
if (( status != 0 )); then
  echo "A training lane failed; evaluation will not start" >&2
  exit 1
fi
bash "$root/evaluate_two_items_20261019.sh" "$nestle" "$stars" "$multi"
