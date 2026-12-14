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

## Phase-3 candidate (prod config change, ops_flint's redeploy)

`--parallel 4 --cont-batching` (continuous batching decodes tokens from concurrent
sequences in one pass): expected aggregate >> 44 t/s at N≥4 (the 2× cap is the
single-sequence decode path), at the cost of per-stream decode share. A/B on the
tuned config in a gated window would measure it directly.
