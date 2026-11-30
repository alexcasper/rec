#!/usr/bin/env bash
# rec-muy it18: Axis L — det x2 (l4k lib + L4 bank, expect canonical bba950cd06bd) + ABBA l4k(L4 bank) vs w8f(row-major bank)
set -uo pipefail
source ~/rec-ve/e2e-env.sh >/dev/null 2>&1; source ~/opt/rocm-env.sh >/dev/null 2>&1
STDCPP=$(dirname "$(find /nix/store -maxdepth 4 -name libstdc++.so.6 -path "*lib*" 2>/dev/null | head -1)")
export LD_LIBRARY_PATH=/home/dusk/opt/rocm-10.0.0/lib:$STDCPP
unset HSA_OVERRIDE_GFX_VERSION
H=~/rec-ve/i8/h; MK=$H/engine/native/megakernel_hip
OUT=~/rec-ve/i8/it18-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $OUT
L4=~/rec-ve/i8/l4k/flint_mid.so; W8F=~/rec-ve/i8/it14-20261128T030255Z/wpin/flint_mid.so
L4BANK=~/rec-ve/m3prep/mid-prod-L4.bank; RMBANK=~/rec-ve/m3prep/mid-prod.bank
log(){ echo "$(date -u +%H:%M:%SZ) $@" | tee -a $OUT/summary.log; }
D=$(ls -d /sys/class/drm/card*/device 2>/dev/null | head -1)
gate(){ for try in $(seq 1 240); do
    f=$(ps -eo args | grep -cE "[f]lint_full_driver|[m]3_depth_gate|[m]3_emit_wrap512")
    q=$(ss -tn state established "( sport = :8990 )" 2>/dev/null | tail -n +2 | wc -l)
    b=0; for i in 1 2 3; do bb=$(cat $D/gpu_busy_percent 2>/dev/null); b=$((b + ${bb:-0})); sleep 1; done
    if [ "$f" -eq 0 ] && [ "$q" -eq 0 ] && [ "$b" -lt 15 ]; then log "GATE OK try=$try busy3s=$b qwenESTAB=$q drivers=$f"; return 0; fi
    sleep 60; done; log "GATE MISS busy3s=$b"; return 1; }
det(){ gate || { log "det $3 SKIPPED (gate)"; return 1; }
  $PY $H/scripts/m3_depth_gate.py --rehearsal --lib "$2" --bank "$4" \
    --off ~/rec-ve/m3prep/mid-prod.off.npy --ckpt ~/rec-ve/ckpt-pp2/mid-prod \
    --out $OUT/det_$3 --case depth8192 --builds int8kv --repeats "$1" --budget-s 900 > $OUT/det_$3.log 2>&1
  grep -E "DETERMINISM|md5" $OUT/det_$3.log | sed "s/^/det[$3] /" | cut -c1-200 | tee -a $OUT/summary.log; }
win(){ local T=$1 LIB=$2 BK=$3
  gate || { log "[$T] SKIPPED (gate)"; return 1; }
  $PY $MK/flint_full_driver.py --rehearsal --override-approved --lib "$LIB" --bank "$BK" \
    --off ~/rec-ve/m3prep/mid-prod.off.npy --ckpt ~/rec-ve/ckpt-pp2/mid-prod --workers 16 --mode 3 \
    --window-bench $OUT/w_$T.json --rows short,ctx8192 --pairs 12 --budget-s 900 --prefill-deadline-s 600 > $OUT/w_$T.log 2>&1
  grep -E "ROW |window bench|ABORT" $OUT/w_$T.log | sed "s/^/[$T] /" | cut -c1-200 | tee -a $OUT/summary.log; }
det 2 "$L4" l4 "$L4BANK"
win l4 "$L4" "$L4BANK"
win w8f "$W8F" "$RMBANK"
log "done"
