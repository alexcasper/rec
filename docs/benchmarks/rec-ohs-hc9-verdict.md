# rec-ohs hill-climb hc9 verdict: noise-floor calibration, pool exhausted (2026-12-03)

## Basis

hc9 (12-03 10:55–11:14Z, w17:pQ, dusk) ran two legs, both gated under the repaired protocol
(det ×2 canonical `bba950cd06bd`, wrap512 fp32kv 1e-4 / fp32_bf16kv 1e-3, ppl_rel <1%,
depth8192 bf16kv kernel-vs-incumbent differential). All rows 12/12 stable pairs; cotenants
flint/e4b/qwen down per line.

## Leg 1 — A/A self-ABBA (LOPD2 vs LOPD2, same binary both arms): noise floor

Aggregate window mean: **185.09 short / 32.23 ctx8192** (12/12 + 12/12).

Per-pair values inside one window drift **systematically with cumulative decode depth**
(short: 213.8 → 160.8 tok/s across the 12 pairs as pair depth grows 4→352; ctx pairs spread
29.7–38.8, CV ~7.7%). The ABBA alternation cancels this drift in the aggregate, but the
**window mean itself carries ±3–4% cross-window variance** for the same binary:

| window (same emits) | short | ctx8192 |
|---|---|---|
| hc8 BASE arm | 185.05 | 32.47 |
| hc8 SHRINK1 arm | 197.96 | 31.30 |
| hc9 A/A | 185.09 | 32.23 |

**Consequence: aggregate ABBA deltas smaller than ~3% are not usable evidence.** This
retroactively bounds every accept/reject margin below ~3% in the hc1–hc8 series (including
LOPD2's +1.5% ctx promotion basis — the promotion still stands on its two independent
both-tier windows with the +5.26% confirmation leg, but the precision claim is now
noise-bounded).

## Leg 2 — SHRINK0 (GEPA_SHRINK=0, tails back inline): same-binary calibration

Gates: det ×2 canonical; pp2 fp32kv 1.25e-6 / fp32_bf16kv 1.55e-4 PASS; ppl identical to
LOPD2 (177710.2872); depth8192 differential — byte-parity regime. ABBA: **185.39 / 32.29**
vs hc8 BASE 185.05/32.47 — deltas +0.18% / −0.55%, **far inside the noise floor**.

## Verdict

1. SHRINK0 ≡ LOPD2 (byte-parity, deltas within noise) — confirms the calibration.
2. **The mutation pool is exhausted**: all SHRINK-family variants are byte-identical to the
   base (hc8 SHRINK1 + hc9 SHRINK0); no variant beats LOPD2 on signal.
3. **STOP hill-climb iterations** on this config. Next movement requires a new structural
   lever — rec-9t8-class bandwidth levers (or an alex ruling changing the target).
4. Run-of-record remains **LOPD2** (pending-alex #40; push/production promotion HELD).

## Notes

- Pane was 429-blocked 12:56–21:10Z (delivery outage); this ledger was written after recovery.
- Artifacts: `hc9-20261203T105522Z` (A/A + SHRINK0) and `hc8-20261203T095422Z` (BASE refs)
  on dusk.
