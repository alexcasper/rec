# rec-pj6 Phase 1: concurrency ladder on the live tuned :8080 endpoint (2026-12-14)

Run: 14:03–14:19Z, ungated per ops_flint GO (box quiet post-cutover). Endpoint:
Qwen4-35B-A3B Q4_K_M, Vulkan, -ub 2048, single slot (no --parallel/--cont-batching).
Prompts: 512-token judge prompt, max_tokens 512, seed 42, temp 1.0. Levels
N=1/2/4/8 parallel streams × 2 reps. Evidence: `dusk:~/rec-ve/qwen4-mt/20261214T140321Z/`.

## Results (both reps agree within noise)

| N streams | per-stream decode t/s | aggregate t/s | wall for all N×512 tok |
|---|---|---|---|
| 1 | 21.5–22.2 | 21.5–22.2 (= solo ✓) | ~23 s |
| 2 | 16.6 | **33.2** | ~31 s |
| 4 | 10.8–10.9 | **43.0–43.6** | ~47 s |
| 8 | 5.5–10.9 | **43.6–43.7 — saturated** | ~94 s |

## Findings

1. **Aggregate throughput caps at ~43.7 t/s ≈ 2× solo**, reached at N=4; N=8 adds
   nothing (wall doubles, per-stream splits 5.5–10.9 — uneven slot rotation).
2. **No foreign-client contamination observable**: every row's re-run reproduced
   the original within noise (a ccg interleave would perturb wall-times). The
   harness's CONTAMINATED tags were false positives — a word-splitting bug in the
   /metrics delta parsing (awk positions collapse when `echo "$M0 $M1"` joins the
   two-line snapshots); the tag logic is void, the timing data is the evidence.
3. Serial-serving cap signature confirmed (ops_flint's Phase-3 hypothesis): with
   one slot, concurrency beyond 2 streams is pure queuing — per-stream latency
   scales linearly with position in queue while aggregate stays flat.
4. TTFT under load: N=8 last stream waits ~70 s before generation starts
   (wall 93.7 s vs 23 s solo) — judge-class clients behind a burst see minute-scale
   queueing, consistent with the fleet's ccg-cycle complaints.

## Phase 1b: SAME LADDER on the batched config (ops_flint redeploy 14:19Z:

`--parallel 4 --cont-batching`, n_slots=4 @ 32k ctx/slot, no solo regression —
ops_flint in-band: solo 22.42 t/s, prefill 228.4, TTFT 0.78 s). Run
14:20:48–14:31Z, evidence `dusk:~/rec-ve/qwen4-mt/20261214T142048Z/`.

| N streams | per-stream t/s | aggregate t/s | serial agg (Phase 1) |
|---|---|---|---|
| 1 | 21.5–22.1 | 21.5–22.1 | 21.5–22.2 |
| 2 | 17.1 | 33.2–34.2 | 33.2 |
| 4 | 11.0–11.2 | 43.9–44.7 | 43.0–43.6 |
| 8 | 5.6–11.3 | **44.9–45.0** | 43.6–43.7 |

### A/B verdict

- **Aggregate cap does NOT move**: ~44 → ~45 t/s (+2–3%). Slot-occupancy gauge
  confirms real co-batching (`n_busy_slots_per_decode` 2.84–2.89 during N=8), so
  the cap is **decode STEP-RATE**: ~10 batched steps/s, per-step cost scaling
  with batched token count. The gfx1150 Vulkan decode path is step-bound, not
  per-token-bandwidth-bound — the same conclusion as the backend row (22.5
  config-invariant) from a different angle.
- **TTFT collapses**: 4 concurrent streams all receive first byte in
  **65–106 ms** (streaming spot-check) vs minute-scale queueing on serial —
  the last-of-8 stream no longer waits ~70 s. This is the real win: bursty
  fleet clients (ccg cycles) get immediate starts and equal-share finishing
  instead of minute-scale queue latency.
- Contamination guard clean (parser fixed): 0 false tags, 0 re-runs needed.

## Phase 2: foreign-cotenant ABBA (gated window, :8080 live throughout)

Rails honored: cotenant = ffmpeg VAAPI 1080p60 h264 encode (≪5G UMA), watchdog
armed (5 s /health + DeviceLost poll — never fired), 20-min cap, config frozen.
Run 14:36:43–14:39:42Z (first attempt void: same `wait`-on-watchdog bug as the
MTP probe — fixed with curl-pid waits), evidence
`dusk:~/rec-ve/qwen4-mt-p2/20261214T143643Z/`.

| row | aggregate t/s | per-stream t/s |
|---|---|---|
| A1 solo | 44.31 | 11.10–11.12 |
| **B cotenant (VAAPI encode)** | **29.22 (−34%)** | 7.31 |
| A2 solo | 44.87 | 11.22–11.24 |

Solo reproducibility ±0.6%; recovery instant on cotenant exit; /health 200
throughout; no RADV events.

## Phase-3 partition proposal (evidence-backed)

1. **No hard partition needed for small cotenants.** On UMA the shared resource
   is memory bandwidth; a ≤5G media-encode class costs a bounded −34% decode
   (44→29 t/s aggregate at N=4) with instant recovery. The historical ~10 t/s
   catastrophe was the serial config amplifying contention into queue latency —
   the batched config keeps every stream flowing through the penalty.
2. **Keep `--parallel 4 --cont-batching`**: it converts cotenant contention from
   queue-latency (minutes) into throughput-share (−34%), the correct failure
   mode for a multi-client fleet endpoint.
3. **Class convention over kernel knobs**: large GPU cotenants (a second
   inference server) stay forbidden (RADV DeviceLost history). Media/batch GPU
   jobs on dusk are acceptable alongside the endpoint at ≤5G; if a heavier class
   is ever needed, propose a fresh gate with its own ABBA row.
4. **SLO guidance**: judge legs get ≥7.3 t/s/stream worst-case at N=4 under a
   media cotenant (vs 11.2 solo) — schedule ccg bursts to avoid known heavy
   GPU jobs rather than engineering priorities; measured contention is bounded.

## Addendum (2026-12-18): live long-context observation under IPO pilot load

First external sustained client (CPL IPO corpus pilot, 2 streams, ~16-25k tok
prompts): live 30s sample showed **41.7 t/s aggregate decode at 2 streams** —
above the 33-34 N=2 band from the 512-tok ladder above; long-context decode
behaves better than the short-prompt ladder predicts. Fresh-token prefill probe
same day: 12,831 tok at **482.5 t/s** wall-clock (batched config, solo request).
Treat pilot-observed per-stream/aggregate as the ground truth for long-context
workloads; ladder numbers remain canonical for short judge-class prompts.

Interleave nuance (CPL observation, 2026-12-18): per-stream decode under
cont-batching reads ~10.5 t/s at N=2 (vs 17.1 ladder) because the sibling
stream's 25k prefill executes as ubatch-2048 slices in the same batched steps
as this stream's decode tokens — wall-clock per-stream collapses by the
sibling's prefill duty cycle while aggregate throughput is preserved. For
prefill-heavy clients, quote per-stream as "effective incl. interleave" and
use integrated aggregate totals for capacity claims; ladder per-stream numbers
are decode-phase-only.
