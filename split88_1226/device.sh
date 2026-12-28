#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CARD=$1
shift
case "$CARD" in
 0) id=${TRAIN_GPU_0_UUID:?set TRAIN_GPU_0_UUID}; min=9100;;
 1) id=${TRAIN_GPU_1_UUID:?set TRAIN_GPU_1_UUID}; min=9100;;
 *) exit 3;;
esac
exec 6>>card$CARD.lock
flock -n 6 || exit 4
test "$(nvidia-smi -i "$CARD" --query-gpu=uuid --format=csv,noheader)" = "$id"
test "$(nvidia-smi -i "$CARD" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt "$min"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$id
export PATH="${ISAAC_BIN:?set ISAAC_BIN}:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec python -u sim88.py "$@"
