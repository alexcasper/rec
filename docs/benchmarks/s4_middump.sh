#!/usr/bin/env bash
# rec-7wr g64 MID-DUMP DIAGNOSTIC WINDOW RUN - fire ONLY inside an inf_amd-granted window.
# mode-3 (g64-int8) short row, 1 pair, 2 dumped decode steps -> s4-middump/<ts>/dump.npz
# Readout (lane-side, post-window): diff dump.npz [steps, nl, stride] slots K8/V8/KSC/Q/ATTN
# against the CPU emulation of the same positions to pin the wrong index/fold directly.
set -uo pipefail
source ~/rec-ve/e2e-env.sh >/dev/null 2>&1; source ~/opt/rocm-env.sh >/dev/null 2>&1; unset HSA_OVERRIDE_GFX_VERSION
# Resolve the AMD drm card index at run time (dusk card index flips between boots; was hardcoded card0)
C=$(for d in /sys/class/drm/card[0-9]*/device; do [ -r "$d/vendor" ] && [ "$(cat "$d/vendor" 2>/dev/null)" = "0x1002" ] && { echo "$d"; break; }; done)
[ -n "$C" ] || { echo "FATAL: no AMD drm card found" >&2; exit 2; }
OUT=~/rec-ve/s4-middump/$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$OUT"
log(){ echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$OUT/window.log"; }
log "preflight: failed_units=$(systemctl --failed --no-legend 2>/dev/null | wc -l) devcoredump=$(ls $C/devcoredump 2>/dev/null | wc -l) gpu_busy=$(cat $C/gpu_busy_percent) vram_free=$(awk -v t=$(cat $C/mem_info_vram_total) -v u=$(cat $C/mem_info_vram_used) 'BEGIN{printf \"%.1fGiB\",(t-u)/2^30}')"
[ "$(systemctl --failed --no-legend 2>/dev/null | wc -l)" = 0 ] || { log "ABORT: failed units"; exit 2; }
ls $C/devcoredump >/dev/null 2>&1 && { log "ABORT: stale devcoredump"; exit 2; }
MK=~/rec-ve/gepa/h/engine/native/megakernel_hip
LIB=~/rec-ve/g64-build/flint_full_middump.so
sha256sum "$LIB" | tee -a "$OUT/window.log"
log "launch: mode 3, rows=short, pairs=1, dump-steps=2, budget 240 s"
$PY $MK/flint_full_dumpdrv.py --lib "$LIB" --bank ~/xh7/flint-int4.bank --ckpt ~/xh7/flint-int4 \
    --mode 3 --rows short --pairs 1 --budget-s 240 --dump-steps 2 --dump-out "$OUT/dump.npz" \
    --window-bench "$OUT/window.json" > "$OUT/driver.log" 2>&1 &
PID=$!
echo "$PID" > "$OUT/launch.pid"
log "driver pid $PID - watchdog attending"
bash ~/rec-ve/hangsafe_watch.sh "$PID" "$OUT" 420; WRC=$?
wait "$PID" 2>/dev/null; DRC=$?
log "driver rc=$DRC watchdog rc=$WRC (3=hang-sig 4=budget)"
grep -E "ROW|window bench|MID_DUMP|ABORT|REFUS|Exception" "$OUT/driver.log" | tail -8 | tee -a "$OUT/window.log"
log "S4-MIDDUMP $([ $DRC = 0 ] && [ $WRC = 0 ] && echo PASS || echo FAIL) -> evidence $OUT"
