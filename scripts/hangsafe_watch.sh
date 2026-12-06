#!/usr/bin/env bash
# rec-7wr hang-safe watchdog (alex verdict 2026-12-05, item 1).
# Runs alongside ANY dusk GPU session. Watches for the ring-timeout signature
# (ring gfx timeout / devcoredump) and for session liveness; on trigger it
# captures evidence, kills the session pid, and appends to the incident log
# BEFORE the amdgpu reset cascade can wedge the box.
#
# Usage: hangsafe_watch.sh SESSION_PID LOGDIR [BUDGET_S]
#   SESSION_PID - exact pid of the supervised GPU process (never a pgrep pattern;
#                 the pgrep self-match class of polling bug is banned here)
#   LOGDIR      - session artifact dir; evidence written to $LOGDIR/hangwatch/
#   BUDGET_S    - hard wall-clock budget for the session (default 600).
# Exit codes: 0 clean session exit; 3 hang signature captured; 4 budget breach kill.
set -u
PID="${1:?usage: hangsafe_watch.sh SESSION_PID LOGDIR [BUDGET_S]}"
LOGDIR="${2:?LOGDIR required}"
BUDGET="${3:-600}"
W="$LOGDIR/hangwatch"; mkdir -p "$W"
INCIDENT="$W/incidents.log"

ev() {  # capture evidence snapshot
  echo "=== $1 $(date -u +%FT%TZ)" >> "$INCIDENT"
  journalctl -k --no-pager -n 40 2>/dev/null | grep -Ei "amdgpu|ring |devcoredump|gpu reset|wedg" | tail -15 >> "$INCIDENT" || true
  ls -la /sys/class/drm/card*/device/devcoredump 2>/dev/null >> "$INCIDENT" || true
}

kill_session() {
  kill -TERM "$PID" 2>/dev/null
  sleep 3
  kill -KILL "$PID" 2>/dev/null
}

T0=$(date +%s)
while :; do
  # 1. exact-pid liveness (no pattern matching, ever)
  if ! kill -0 "$PID" 2>/dev/null; then
    if grep -Eqi "ring gfx.*timeout|devcoredump" <(journalctl -k --no-pager --since "-90 sec" 2>/dev/null) \
       || ls /sys/class/drm/card*/device/devcoredump >/dev/null 2>&1; then
      ev "HANG-SIGNATURE at session exit (pid $PID gone, ring/devcoredump present)"
      echo "WATCHDOG: hang signature on session exit" >&2
      exit 3
    fi
    echo "WATCHDOG: session pid $PID exited clean $(date -u +%FT%TZ)" >> "$INCIDENT"
    exit 0
  fi
  # 2. ring-timeout signature while alive -> capture, kill fast, do not wait for MODE2
  if journalctl -k --no-pager --since "-30 sec" 2>/dev/null | grep -Eqi "ring gfx.*timeout|devcoredump"; then
    ev "RING-TIMEOUT while pid $PID alive - killing session"
    kill_session
    exit 3
  fi
  # 3. hard budget
  NOW=$(date +%s)
  if [ $((NOW - T0)) -gt "$BUDGET" ]; then
    ev "BUDGET $BUDGET s breached while pid $PID alive - killing session"
    kill_session
    exit 4
  fi
  sleep 5
done
