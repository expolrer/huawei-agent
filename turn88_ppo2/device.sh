#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CARD=$1
shift
case "$CARD" in
 0) id=${TRAIN_GPU_0_UUID:?set TRAIN_GPU_0_UUID}; min=6000;;
 1) id=${TRAIN_GPU_1_UUID:?set TRAIN_GPU_1_UUID}; min=6000;;
 *) exit 3;;
esac
test "$(nvidia-smi -i "$CARD" --query-gpu=uuid --format=csv,noheader)" = "$id"
test "$(nvidia-smi -i "$CARD" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt "$min"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$id
export PATH="${ISAAC_BIN:?set ISAAC_BIN}:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
case "$WORKER" in
 0) cores=0,1,8-11;;
 1) cores=2,3,12-15;;
 2) cores=4,5,16-19;;
 3) cores=6,7,20-23;;
 *) exit 41;;
esac
exec taskset -c "$cores" python -u sim88.py "$@"
