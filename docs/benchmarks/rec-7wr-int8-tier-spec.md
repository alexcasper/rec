# rec-7wr int8-tier tolerance spec (g64-int8, full Flint geometry)

Status: LANDED 2026-12-06 per alex tier pick (via Bedivere, com_discord):
g64-int8 is the target e2e KV tier; bf16 demoted to optional validation rung.
Calibrated from the rec-7wr bake-off evidence (score_tiers_fullgeom.py,
cached logits `scores/emu_g64_int8_*.npy`, 3 cases × 24 rows, dawn CPU,
emulated-scheme vs fp32 reference).

## Measured g64-int8 evidence being calibrated against

| case    | step_rel   | last_rel   | flips>5e-3 (margins)      | ppl_rel |
|---------|-----------|-----------|---------------------------|---------|
| short4  | 1.48e-01  | 2.67e-02  | 2 (0.20, 0.37)            | -3.5% (small-n volatile) |
| chat    | 1.04e-01  | 1.57e-02  | 4 (0.08, 0.16, 0.45, 0.64)| +0.25%  |
| wrap512 | 1.32e-01  | 2.77e-02  | 2 (0.28, 0.30)            | +0.06%  |

## The g64-int8 tier (binding)

1. **step_rel ≤ 2.0e-1** — max observed 1.48e-01 → 1.35× headroom.
2. **last_rel ≤ 5e-2** — max observed 2.77e-02 → 1.8× headroom.
3. **ppl_rel < 1%** on the frozen eval_set_full_v1-scale set (rec-kcb binding
   lineage, sha 1b06d928-scale real text; the 24-row suite is directional only).
   This is the PRIMARY quality gate: g64 passes chat/wrap512 today (+0.25% /
   +0.06%); short4 -3.5% is small-n volatile and re-measures at eval-set scale.
4. **Flip-rate disclosure, not zero-gate.** The g64 flips are NOT near-ties —
   margins 0.08–0.64 (fp32 is confidently wrong-vs-emu there), so a TIE_TOL-style
   near-tie exclusion cannot admit them. Instead: report flips/24 per case; the
   quality claim is carried by gate 3. This tier does NOT certify token-level
   fp32 fidelity — it certifies distribution-level quality within 1% ppl.
5. **N-repeat determinism byte-identical** (existing full-config binding tier,
   unchanged).

## Calibration rationale

- The tier values are calibrated to admit the measured g64-int8 deviation with
  <2× headroom per logit criterion — they are NOT absolute quality claims. An
  absolute logit-fidelity claim is impossible at full geometry: the scheme's own
  fp32-vs-scheme deviation (1e-1 class) is 10–70× any plausible tight rtol
  (the rec-kcb ill-posedness, generalized).
- Quality semantics shift from "logits match fp32" to "perplexity within 1% of
  fp32 + deterministic emits" — the rec-pp2/rec-kcb ppl lineage, which is the
  binding alex's (ii)-provisional order endorsed and the tier pick confirms.
- Recalibration is offline: all emu logits are cached
  (`scores/emu_g64_int8_{short4,chat,wrap512}.npy` + baselines); changing a tier
  value needs only a re-evaluation run, no forwards.

## Payoff metrics (full Flint geometry, 14 full + 35 sliding layers, 4 kv-heads, 128 dim)

KV cache bytes: fp32 = 4 B/elem; g64-int8 = 1 B/elem + 2 fp32 scales per
(head,position) row of 128 (a +6.25% overhead on the int8 payload).

| ctx     | fp32 KV   | bf16 KV  | g64-int8 KV | bytes saved vs fp32 |
|---------|-----------|----------|-------------|---------------------|
| 8 192   | 0.51 GiB  | 0.25 GiB | 0.134 GiB   | ~0.37 GiB (3.7×)    |
| 16 384  | 0.94 GiB  | 0.47 GiB | 0.251 GiB   | ~0.69 GiB           |
| 32 768  | 1.82 GiB  | 0.91 GiB | 0.483 GiB   | ~1.34 GiB           |
| 65 536  | 3.57 GiB  | 1.78 GiB | 0.948 GiB   | ~2.62 GiB           |
| 131 072 | 7.07 GiB  | 3.53 GiB | 1.878 GiB   | ~5.19 GiB (3.8×)    |

Extended-context ceiling (48 GiB envelope, model 18.5 GiB, 4 GiB working set):
**g64-int8 ≈ 1.79 M tokens vs fp32 ≈ 476 k (3.8×)** — deep-context headroom is
the payoff, not the 8k row (KV is only 0.13 GiB there).

## What remains for the e2e run (deliverable b)

1. Kernel wiring: the current mode-3 int8 path is per-row (rec-ywy v1.1) — g64
   needs the scale granularity bumped to 2 scales per 128-row (write side
   computes per-64 absmax; read side folds two scales). Small edit to
   `mid_generate_impl`'s KV8 write/read; no new kernels, layout/rings unchanged
   (rec-ywy). Patch to be prepared as a diff vs origin (kernels worktree is
   orphaned with foreign WIP in the same file — not edited in place).
2. GPU bring-up under the hang-safe protocol s1–s3 (BLOCKED: no flint seat /
   window for the first supervised touch — blocker ledgered 12-06).
3. Scoring: kernel emit vs fp32 reference under this spec + determinism + the
   tok/s row (expectation: unchanged-or-better — byte traffic drops 3.7×).
