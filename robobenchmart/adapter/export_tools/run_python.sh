#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$ROOT/home" TMPDIR="$ROOT/tmp"
mkdir -p "$HOME" "$TMPDIR"
unset PYTHONHOME
export PYTHONPATH="$ROOT/runtime/overlay:$ROOT/project:$ROOT/dexgraspvla:$ROOT/control"
export PYTHONPYCACHEPREFIX="$ROOT/cache/pycache"
export LD_LIBRARY_PATH="$ROOT/runtime/base/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$ROOT/cache" TORCH_HOME="$ROOT/cache/torch"
export HF_HOME="$ROOT/cache/huggingface" CUDA_CACHE_PATH="$ROOT/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/torchinductor" TRITON_CACHE_DIR="$ROOT/cache/triton"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline XFORMERS_DISABLED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
exec "$ROOT/.venv/bin/python" "$@"
