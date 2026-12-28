#!/usr/bin/env bash
set -uo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rbm="${ROBOBENCHMART_ROOT:-$HOME/robot/RoboBenchMart}"
gpu="${1:-0}"
if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 [gpu-id]" >&2
  exit 2
fi

cd "$root"
shopt -s nullglob
for episode in data/fanta_fixed_arm/seed_*.npz; do
  report="${episode%.npz}.replay.json"
  if [[ -f "$report" ]]; then
    continue
  fi
  if env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 \
      "$rbm/.venv/bin/python" -u "$root/replay_episode.py" \
      --episode "$episode" --scene-dir "$rbm/demo_envs/pick_to_basket" \
      > "${episode%.npz}.replay.log" 2>&1; then
    echo "verified $episode" >&2
  else
    echo "failed $episode (see ${episode%.npz}.replay.log)" >&2
  fi
done
