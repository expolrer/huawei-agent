#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 7>>../split88_1226/dispatch.lock
flock -n 7 || exit 11
run=dual
width=${1:-18}
[[ "$width" =~ ^(9|18|27)$ ]]
test "$(readlink -f dual)" = "$(readlink -f ./dual)"
[[ "$run" =~ ^dual[a-z0-9_]*$ ]] || exit 7
mkdir -p "$run" logs
test ! -e ../upright_monitor_1227/STOP && test ! -e ../turn88_1227/STOP && test ! -e ../turn88_ppo1/dual/stop || exit 8
test ! -e "$run/pause_after_batch" || exit 8
test ! -L "$run" && test ! -e ../watch88_1227/PAUSE && test ! -e ../split88_1226/dual/stop || exit 8
test ! -e "$run/stop" || exit 8
test -e ../batch88/g01/pause_after_batch && test -e ../depth88_v1/run01/pause_after_batch || exit 8
for other in ../batch88/dispatch.lock ../depth88_v1/depth.lock; do flock -n "$other" true || exit 9; done
exec 8>>../depth88_v3/dispatch.lock
flock -n 8 || exit 13
test -e ../depth88_v3/dual/pause_after_batch && test -s "$run/state.json" || exit 14
exec 5>>../split88_1226/card0.lock
exec 6>>../split88_1226/card1.lock
flock -n 5 && flock -n 6 || exit 19
for g in 0 1;do
 test "$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 13500 || exit 20
done
stamp=$(date +%s%N)
python3 setup.py "$stamp" "$width"
echo "$run" > active
echo "$width" > active_width
echo "$stamp" > "$run/stamp"
export GLOO_SOCKET_IFNAME=lo
for n in 0 1 2 3;do
 name="../turn88_ppo2/logs/${run}_${n}_${stamp}.log"
 echo "$name" > "$run/log$n"
 WORKER="$n" bash device.sh "$((n%2))" "$width" train "$run" "$stamp" >"$name" 2>&1 </dev/null &
 echo "$!" > "$run/pid$n"
 # Avoid concurrent Kit scripting extension cache initialization.
 if (( n < 3 )); then sleep 2; fi
done
for n in 0 1 2 3;do
 wait -n || { touch "$run/abort_$stamp";wait;exit 21; }
done
