#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd -- "$root"
action=${1:-preflight}
case "$action" in
    preflight|align|baseline) ;;
    *) printf 'Usage: %s [preflight|align|baseline]\n' "$0" >&2; exit 2 ;;
esac

python="$root/sim_runtime_v01/venv/bin/python"
source="$root/recovery_full_shelf.Je35cnRJ"
assets="$root/shelf_recovery_assets_v01"
shelf="$root/data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
calibration="$root/recovery_v01/shelf_calibration.json"
stations="$root/audits/recovery_v02/full_shelf_aligned_36.ldGv2BjX/work/aligned_stations.json"
out_root="${RECOVERY_OUTPUT_ROOT:-$root/runs_96}"
case "$out_root" in
    /*) ;;
    *) printf 'RECOVERY_OUTPUT_ROOT must be absolute\n' >&2; exit 2 ;;
esac
mkdir -p -- "$out_root"
exec 9>"$out_root/.recovery_gpu.lock"
flock -n 9 || { printf 'Another recovery run is using this output root\n' >&2; exit 1; }
gpu_jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$gpu_jobs" ]]; then
    printf 'GPU already has compute jobs: %s\n' "$gpu_jobs" >&2
    exit 1
fi

export PYTHONDONTWRITEBYTECODE=1
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export MS_ASSET_DIR="$root/sim_runtime_v01/ms_assets"
export XDG_CACHE_HOME="$out_root/cache"
export CUDA_VISIBLE_DEVICES=0
test -r "$VK_ICD_FILENAMES"
run=$(mktemp -d "$out_root/$action.XXXXXXXX")
printf 'Output: %s\n' "$run"
exec > >(tee -a "$run/run.log") 2>&1
"$python" -B -c 'import sys, numpy, scipy, sapien, mani_skill, mplib, torch; assert sys.version_info[:2] == (3, 10); print(sys.version, "torch", torch.__version__, "cuda build", torch.version.cuda)'

if [[ "$action" == preflight ]]; then
    PYTHONPATH="$source" "$python" -B -c 'from probe_simulation import renderer_probe; renderer_probe("cuda:0")'
elif [[ "$action" == align ]]; then
    "$python" -B "$source/full_shelf_aligned_station.py" --assets "$assets" --calibration "$calibration" \
        --published-shelf "$shelf" --out "$run/work"
else
    "$python" -B "$source/full_shelf_supported_transfer.py" --assets "$assets" --calibration "$calibration" \
        --published-shelf "$shelf" --out "$run/work" --aligned-stations "$stations" \
        --aligned-stations-sha256 4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9 \
        --planner "$source/frozen_fixture/frame_consistent_planner.py"
fi
