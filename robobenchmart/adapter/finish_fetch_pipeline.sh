#!/usr/bin/env bash
# Wait for the launched Fetch training run, then evaluate its final checkpoint.
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 <training-process-pid>" >&2
  exit 2
fi

train_pid="$1"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
checkpoint="$root/outputs/fetch_fixed_fanta_v1/checkpoints/latest.ckpt"
training_log="$root/outputs/fetch_fixed_fanta_v1/logs.json.txt"
oracle_dir="$root/data/eval_oracle"
auto_dir="$root/data/eval_auto"
prior_dir="$root/data/eval_auto_prior"
qwen_pid=""

cleanup() {
  if [[ -n "$qwen_pid" ]]; then
    kill -- "-$qwen_pid" 2>/dev/null || true
    wait "$qwen_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "Waiting for Fetch training PID $train_pid"
while kill -0 "$train_pid" 2>/dev/null; do
  sleep 60
done

python3 - "$training_log" "$checkpoint" <<'PY'
import json
import sys
from pathlib import Path

log, checkpoint = map(Path, sys.argv[1:])
if not checkpoint.is_file() or checkpoint.stat().st_size < 1_000_000:
    raise SystemExit("Training stopped without a usable final checkpoint")
rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
finals = [row for row in rows if row.get("epoch") == 124 and "val_loss" in row]
if not finals:
    raise SystemExit("Training stopped before completing epoch 124; evaluation will not run")
print(f"Training complete: final train_loss={finals[-1]['train_loss']:.5f}, "
      f"val_loss={finals[-1]['val_loss']:.5f}", flush=True)
PY

if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
  echo "A GPU is occupied after training; refusing to interrupt another process" >&2
  exit 1
fi

echo "Running 10 held-out seeds with simulator instance masks"
bash "$root/run_fetch_eval.sh" oracle 10 1 "$checkpoint" "$oracle_dir"

planner_url="http://127.0.0.1:18001/v1/models"
if ! curl --fail --silent --max-time 5 "$planner_url" | grep -q 'Qwen3-VL-4B-Instruct'; then
  qwen_log="$root/data/qwen_fetch_eval.log"
  setsid bash "$HOME/robot/dexgraspvla/scripts/start_qwen3vl4b_planner.sh" 0 18001 \
    > "$qwen_log" 2>&1 < /dev/null &
  qwen_pid=$!
  ready=false
  for attempt in $(seq 1 240); do
    if ! kill -0 "$qwen_pid" 2>/dev/null; then
      tail -n 50 "$qwen_log" >&2
      exit 1
    fi
    if curl --fail --silent --max-time 5 "$planner_url" | grep -q 'Qwen3-VL-4B-Instruct'; then
      ready=true
      break
    fi
    sleep 2
  done
  if [[ "$ready" != true ]]; then
    echo "Qwen3-VL-4B planner did not become ready" >&2
    exit 1
  fi
fi

echo "Running the same 10 seeds with Qwen -> SAM -> Cutie masks"
bash "$root/run_fetch_eval.sh" auto 10 1 "$checkpoint" "$auto_dir"
python3 "$root/summarize_eval.py" --oracle "$oracle_dir" --auto "$auto_dir" \
  --checkpoint "$checkpoint" --output "$root/data/eval_10_summary.json"

auto_success="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["auto"]["success_count"])' \
  "$root/data/eval_10_summary.json")"
if (( auto_success < 1 )); then
  echo "Strict Qwen-box pipeline had no success; checking the separately labeled training-prior-gated variant"
  bash "$root/run_fetch_eval.sh" auto_prior 10 1 "$checkpoint" "$prior_dir"
  python3 "$root/summarize_eval.py" --oracle "$oracle_dir" --auto "$prior_dir" \
    --automatic-mode auto_prior --checkpoint "$checkpoint" \
    --output "$root/data/eval_10_prior_summary.json"
  prior_success="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["auto"]["success_count"])' \
    "$root/data/eval_10_prior_summary.json")"
  if (( prior_success < 1 )); then
    echo "Neither automatic variant succeeded in 10 seeds; inspect failures and expand demonstrations before 50-seed evaluation"
    exit 0
  fi
  echo "Prior-gated automatic variant passed 1/10; extending oracle and prior-gated evaluations to 50"
  bash "$root/run_fetch_eval.sh" oracle 50 1 "$checkpoint" "$oracle_dir"
  bash "$root/run_fetch_eval.sh" auto_prior 50 1 "$checkpoint" "$prior_dir"
  python3 "$root/summarize_eval.py" --oracle "$oracle_dir" --auto "$prior_dir" \
    --automatic-mode auto_prior --checkpoint "$checkpoint" \
    --output "$root/data/eval_50_prior_summary.json"
  exit 0
fi

echo "Automatic-mask pipeline passed 1/10 gate; extending both modes to 50 seeds"
bash "$root/run_fetch_eval.sh" oracle 50 1 "$checkpoint" "$oracle_dir"
bash "$root/run_fetch_eval.sh" auto 50 1 "$checkpoint" "$auto_dir"
python3 "$root/summarize_eval.py" --oracle "$oracle_dir" --auto "$auto_dir" \
  --checkpoint "$checkpoint" --output "$root/data/eval_50_summary.json"
