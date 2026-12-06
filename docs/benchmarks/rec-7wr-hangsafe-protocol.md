# rec-7wr Hang-Safe Bring-Up Protocol (s1–s3)

Status: AUTHORED 2026-12-06 per alex verdict (fleet-checkin item 1): "hang-safe
protocol FIRST — before ANY GQA relaunch ... ops_rec stays frozen from relaunch
until the protocol is in place and the first supervised touch passes clean."

Evidence base: two unclean resets on dusk in one night (2026-12-04 ~19:14Z,
2026-12-04 21:32:32Z ring gfx_0.0.0 timeout → MES reset fail → MODE2 → box down
22 s after first launch; python SIGABRT in rocr HwExceptionHandler inside
hipDeviceSynchronize, mid_session_run_ex3 / flint_full_gqa.so).

## Hard rules (non-negotiable for every dusk GPU session from ops_rec)

1. **Every launch runs under `scripts/hangsafe_watch.sh <exact-pid> <logdir> <budget>`.**
   Exact pid only — pgrep-pattern polling is banned (it self-matched and fooled the
   12-04 poll). The watchdog polls journalctl for the ring-timeout signature every 5 s,
   captures evidence to `<logdir>/hangwatch/incidents.log`, and TERM/KILLs the session
   before the reset cascade.
2. **Per-stage wall-clock budget** = 3× the stage's clean median + 60 s margin,
   passed as BUDGET_S. Budget breach ⇒ kill + log; never "let it ride".
3. **Pre-touch checklist** (all read-only, logged to the session dir before launch):
   no failed systemd units; no stale devcoredumps
   (`ls /sys/class/drm/card*/device/devcoredump`); VRAM free consistent with no
   orphan allocations; gpu_busy 0; no cotenant GPU processes.
   The 12-04 wedge may have left orphaned VRAM — verify reclaim before s1.
4. **Log every crash + cause on the rec-7wr lineage** (bd append + incident file),
   win or lose. No silent retries.

## Staged bring-up (escalate only on a clean pass)

- **s1 — first-touch supervised smoke (attended):** single shortest case, mode 0
  (fp32kv), 1 pair, budget 240 s. PASS = rc 0, no ring-timeout signature, no
  devcoredump, box still up, cotenants untouched. Any failure ⇒ stay frozen,
  log, and root-cause before any retry.
- **s2 — determinism + short gate:** mode 3 (int8kv) short4 pair + fp32kv byte-parity
  control pair (fd5d3a234976 control must stay byte-identical), budget 600 s.
- **s3 — ctx escalation:** ctx512 then ctx8192, one pair each, budgets scaled from
  clean medians (8k prefill is the long pole — budget from the 614 s r3 row, i.e.
  ≥ 1900 s). Only after s2 is byte-clean and gate-clean.

## What the protocol deliberately does NOT do

- It does not disable amdgpu recovery, change MES/KFD settings, or touch the flint
  llama.cpp serve (hard rule). It is supervision + evidence + staged budgets only.
- It does not claim to prevent all hangs: a mid-launch ring wedge can still trip
  MODE2. The goal is: never launch unsupervised, always catch + log within seconds,
  always know which stage and which config hung.

## First supervised touch

Blocked on: VRAM-reclaim check (post-wedge orphans) + a flint-lane-coordinated
window (hygiene rule: cotenant servers untouched; GQA smoke can run alongside the
incumbent since the 12-04 runs did, but the window owner must agree).
