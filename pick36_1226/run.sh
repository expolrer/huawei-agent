#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CARD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${TRAIN_GPU_1_UUID:?set TRAIN_GPU_1_UUID}
export PATH="${ISAAC_BIN:?set ISAAC_BIN}:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec 6>>"collector_$1.lock"
flock -n 6
test "$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
test "$(df -Pm .|tail -1|awk '{print $4}')" -gt 38000
test "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt "$4"
mkdir "$3"
echo $$ > "$3/pid"
exec nice -n 6 python -u sim88.py "$2" pick "$3" "$1" >"$3/kit.log" 2>&1
