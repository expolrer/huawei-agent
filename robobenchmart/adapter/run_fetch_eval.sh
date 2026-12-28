#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 || $# -gt 6 ]]; then
  echo "Usage: $0 <oracle|auto|auto_prior> <1|10|50> <gpu-id> <fetch-checkpoint.ckpt> <output-dir> [validation-manifest.json]" >&2
  exit 2
fi
mode="$1"
episodes="$2"
gpu="$3"
checkpoint="$(realpath "$4")"
output="$(realpath -m "$5")"
manifest="${6:-}"
eval_args=()
grounding_args=()
if [[ "${FETCH_EVAL_VERIFIED_VIDEO:-0}" == 1 ]]; then
  eval_args+=(--verified-video-mode --audit-stride 1 --save-audit-masks --video-size 512 --stop-after-verified-success)
fi
if [[ "${FETCH_EVAL_REQUIRE_FULL_SUCCESS:-0}" == 1 ]]; then
  eval_args+=(--require-full-success)
fi
if [[ -n "${FETCH_GROUNDING_V3_CATALOG:-}" ]]; then
  eval_args+=(--highres-grounding)
  grounding_args+=(--grounding-v3-catalog "$FETCH_GROUNDING_V3_CATALOG" --grounding-v3-item "${FETCH_GROUNDING_V3_ITEM:?missing exact product}")
fi
if [[ "${FETCH_EVAL_NO_DEBUG_SEED:-0}" == 1 ]]; then
  eval_args+=(--no-debug-seed)
fi
if [[ -n "$manifest" ]]; then
  manifest="$(realpath "$manifest")"
  test -s "$manifest"
  eval_args+=(--validation-manifest "$manifest")
fi
if [[ "$mode" != oracle && "$mode" != auto && "$mode" != auto_prior ]] ||
   [[ "$episodes" != 1 && "$episodes" != 10 && "$episodes" != 50 ]] ||
   [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
  echo "Invalid evaluation mode, count, or GPU" >&2
  exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
policy_entry="${FETCH_POLICY_ENTRYPOINT:-$root/fetch_policy_server.py}"
test -s "$policy_entry"
dex="${DEXGRASPVLA_ROOT:-$HOME/robot/dexgraspvla}"
rbm="${ROBOBENCHMART_ROOT:-$HOME/robot/RoboBenchMart}"
scene="${FETCH_EVAL_SCENE_DIR:-$rbm/demo_envs/pick_to_basket}"
seeds="${FETCH_EVAL_SEEDS_JSON:-$scene/demos/motionplanning/pick_to_basket_fanta_248traj_4workers.json}"
env_id="${FETCH_EVAL_ENV_ID:-PickToBasketContFantaEnv}"
task_prompt="${FETCH_TASK_PROMPT:-Pick up the Fanta Sabor Naranja 2L bottle from the shelf and place it in the basket.}"
sam="$dex/assets/full_pipeline_weights/sam_vit_h_4b8939.pth"
prior="$root/data/fanta_fixed_arm_target_prior.json"
planner_url="${DEXGRASPVLA_PLANNER_BASE_URL:-http://127.0.0.1:18001/v1}"
port="${FETCH_POLICY_PORT:-19081}"

test -s "$checkpoint"
test -d "$scene"
test -s "$sam"
test -s "$dex/third_party/Cutie/weights/cutie-base-mega.pth"
test -s "$seeds"
if [[ "$mode" == auto_prior ]]; then
  test -s "$prior"
fi
if [[ "$mode" != oracle ]]; then
  curl --fail --silent --max-time 5 "${planner_url%/}/models" | grep -q 'Qwen3-VL-4B-Instruct'
fi
if python3 -c 'import socket,sys; socket.create_connection(("127.0.0.1",int(sys.argv[1])),1).close()' "$port" 2>/dev/null; then
  echo "Fetch policy port $port is already in use" >&2
  exit 1
fi

mkdir -p "$output"
policy_log_dir="$output/pipeline_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$policy_log_dir"
server_pid=""
cleanup() {
  if [[ -n "$server_pid" ]]; then
    kill -- "-$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

setsid env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  "$dex/venvs/dexgraspvla-full/bin/python" -u \
  "$policy_entry" \
  --checkpoint "$checkpoint" --gpu 0 --port "$port" \
  --mask-mode "$mode" --sam-checkpoint "$sam" \
  --target-prior-file "$prior" \
  --task-prompt "$task_prompt" \
  --planner-base-url "$planner_url" --log-dir "$policy_log_dir" \
  "${grounding_args[@]}" \
  > "$policy_log_dir/policy.log" 2>&1 < /dev/null &
server_pid=$!

ready=false
for attempt in $(seq 1 300); do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    tail -n 50 "$policy_log_dir/policy.log" >&2
    exit 1
  fi
  if python3 -c 'import socket,sys; socket.create_connection(("127.0.0.1",int(sys.argv[1])),1).close()' "$port" 2>/dev/null; then
    ready=true
    break
  fi
  sleep 2
done
if [[ "$ready" != true ]]; then
  echo "Fetch policy server did not become ready" >&2
  exit 1
fi

env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  "$rbm/.venv/bin/python" -u "$root/eval_fixed_arm.py" \
  --scene-dir "$scene" --seeds-json "$seeds" --env-id "$env_id" --output "$output" \
  --mask-mode "$mode" --policy-port "$port" \
  --first -50 --count "$episodes" --save-video "${eval_args[@]}" \
  >> "$output/eval.log" 2>&1
