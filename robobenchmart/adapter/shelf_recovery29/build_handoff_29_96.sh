#!/usr/bin/env bash
set -euo pipefail

project=/work/robot/robobenchmart-dexgraspvla
cd "$project"
test "$(id -un)" = operator
test "$(hostname -s)" = 316
stage=$(mktemp -d "$project/audits/recovery_v02/handoff_29_96.XXXXXXXX")
printf 'HANDOFF_STAGE=%s\n' "$stage"
mkdir -- "$stage/recovery29-96"
package="$stage/recovery29-96"
frozen=recovery_full_shelf.Je35cnRJ
audits=audits/recovery_v02
shelf=data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work
cal=recovery_v01/shelf_calibration.json
align="$audits/full_shelf_aligned_36.ldGv2BjX"
transfer="$audits/full_shelf_supported_transfer.ZzP60tOn"

sha256sum --quiet -c "$transfer/source.sha256"
sha256sum --quiet -c <<EOF
9470c01771525874ca994d60d37cd8e15988850ee99cfa071309473aa28a3adb  $shelf/manifest.json
2d798aa609a21668c2d468d859be68ecc6621f3a0fbd58f8dc73fe0784d10971  $cal
4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9  $align/work/aligned_stations.json
85956e4029c10a6169c545fa87ddaf33f0c6dff03692dcfe2e5be88f071f8a65  $frozen/frozen_fixture/frame_consistent_planner.py
EOF

for path in shelf_recovery_assets_v01 "$shelf" "$cal" "$frozen" \
    "$align" "$transfer" "$audits/full_shelf_aligned_release.3nfGiaZs" \
    "$audits/full_shelf_feedback_pivot.FK1IFZiS" "$audits/full_shelf_inboard_foot.KxnkjsVF" \
    "$audits/original_pick_standby.jx5PuaHI" \
    sim_runtime_v01/venv sim_runtime_v01/ms_assets; do
    cp -a --reflink=auto --parents -- "$path" "$package"
done
cd "$package"
mkdir development_source
tar -xf - -C development_source
cp -- development_source/{HANDOFF_29_96_ZH.md,run_on_96.sh} .
bash -n run_on_96.sh
sim_runtime_v01/venv/bin/python -B -c '
from importlib.metadata import distributions
print("\n".join(sorted({"{}=={}".format(d.metadata["Name"], d.version)
                       for d in distributions() if d.metadata.get("Name")})))
' > requirements-29.txt
{
    uname -m
    lsb_release -ds
    python3 -V
    nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
} > runtime-29.txt
runlog="$stage/portability_preflight.log"
if ! RECOVERY_OUTPUT_ROOT="$stage/relocated-smoke" bash run_on_96.sh preflight > "$runlog" 2>&1; then
    tail -40 "$runlog" >&2
    exit 1
fi
cp -- "$runlog" .
find . -type l -printf '%P -> %l\n' | LC_ALL=C sort > SYMLINKS.txt
find . -type f ! -path './CONTENTS.sha256' -print0 \
    | LC_ALL=C sort -z | xargs -0 sha256sum > CONTENTS.sha256
sha256sum --quiet -c CONTENTS.sha256
cd "$stage"
cp -- recovery29-96/HANDOFF_29_96_ZH.md .
tar -cf - recovery29-96 | gzip -1 > recovery29-96.tar.gz.partial
gzip -t recovery29-96.tar.gz.partial
mv -- recovery29-96.tar.gz.partial recovery29-96.tar.gz
sha256sum recovery29-96.tar.gz HANDOFF_29_96_ZH.md > SHA256SUMS
sha256sum --quiet -c SHA256SUMS
printf 'HANDOFF_READY=%s\n' "$stage"
stat -c '%n %s bytes' recovery29-96.tar.gz
cat SHA256SUMS
