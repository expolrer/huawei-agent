#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ! "$1" =~ ^[0-9]+$ || ! "$2" =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 <oracle-eval-pid> <new-train-pid>" >&2
  exit 2
fi

oracle_pid="$1"
train_pid="$2"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dex="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
oracle="$root/evaluations/fanta_val50_old22_oracle"
automatic="$root/evaluations/fanta_val50_old22_auto"
checkpoint="$root/outputs/fetch_fixed_fanta_v1/checkpoints/latest.ckpt"
manifest="$root/data/fanta_100/split_manifest.json"
model="$dex/assets/full_pipeline_weights/Qwen3-VL-4B-Instruct"
qwen_pid=""

cleanup() {
  if [[ -n "$qwen_pid" ]]; then
    kill -- "-$qwen_pid" 2>/dev/null || true
    wait "$qwen_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

while kill -0 "$oracle_pid" 2>/dev/null || kill -0 "$train_pid" 2>/dev/null; do
  sleep 30
done

if [[ ! -f "$oracle/results_oracle.jsonl" ]] ||
   [[ "$(wc -l < "$oracle/results_oracle.jsonl")" -ne 50 ]]; then
  echo "Oracle evaluation did not finish all 50 validation seeds" >&2
  exit 1
fi
test -s "$checkpoint"
test -s "$model/model-00001-of-00002.safetensors"
test -s "$model/model-00002-of-00002.safetensors"
mkdir -p "$automatic"

setsid env CUDA_VISIBLE_DEVICES=0 "$dex/venvs/qwen3vl4b/bin/vllm" serve "$model" \
  --host 127.0.0.1 --port 18001 --served-model-name Qwen3-VL-4B-Instruct \
  --dtype float16 --gpu-memory-utilization 0.78 \
  --max-model-len 8192 --max-num-seqs 1 \
  >"$automatic/qwen.log" 2>&1 < /dev/null &
qwen_pid=$!

ready=false
for attempt in $(seq 1 300); do
  if ! kill -0 "$qwen_pid" 2>/dev/null; then
    tail -n 50 "$automatic/qwen.log" >&2
    exit 1
  fi
  if curl --fail --silent --max-time 3 http://127.0.0.1:18001/v1/models |
      grep -q 'Qwen3-VL-4B-Instruct'; then
    ready=true
    break
  fi
  sleep 2
done
if [[ "$ready" != true ]]; then
  echo "Qwen planner did not become ready" >&2
  exit 1
fi

bash "$root/run_fetch_eval.sh" auto 50 1 "$checkpoint" "$automatic" "$manifest"
python3 "$root/summarize_eval.py" \
  --oracle "$oracle" --auto "$automatic" --checkpoint "$checkpoint" \
  --output "$root/evaluations/fanta_val50_old22_summary.json"
