# rec-ohs hill-climb: LOPD2 promoted to run-of-record (hc6, 2026-12-03)

## Promotion

**Run-of-record build:** `LOPD2` = PIN source `flint_mid_megakernel.hip` + `-DGEPA_ATTN_LOP=1 -DGEPA_ATTN_DOT2=1`
(dusk artifact: `~/rec-ve/i8/hc4-20261203T043411Z/LOPD2.so`, 247,640 bytes)

**Solo ABBA (hc4 window, 12-03 04:43–04:45Z, 12/12 stable pairs both tiers, max launch 0.1978 s):**

| build | short tok/s | ctx8192 tok/s |
|---|---|---|
| w8f (prior incumbent) | 188.70 | 31.17 |
| **LOPD2** | **190.88 (+1.16%)** | **31.64 (+1.51%)** |

## Gates (hc6 repaired protocol)

| gate | result |
|---|---|
| det ×2 (depth8192 int8kv) | CANONICAL `bba950cd06bd` |
| pp2 wrap512 fp32kv (≤1e-4) | PASS — step max_rel 1.64e-6 |
| pp2 wrap512 fp32_bf16kv (≤1e-3) | PASS — 1.55e-4 |
| pp2 wrap512 production-bf16kv logit tier (1e-3) | **RETIRED** — fails identically for the byte-parity incumbent (arbiter: 5.906e-3 / 1.353e-1); unattainable by construction (torch R1-vs-R0 self-divergence 23% item-max); superseded by the two gates below |
| depth8192 production-bf16kv kernel-vs-incumbent differential | **ZERO** — max_abs 0.000, all logits/experts/tokens byte-identical to w8f |
| ppl (eval_set_full_v1, 1528 items, production bf16kv) | PASS — ppl 177710.2872 = w8f exactly (+0.0000%) |

## Byte-parity disclosure

LOPD2 is byte-identical to w8f on: int8kv depth8192 emits (det ×2), production bf16kv depth8192
emits (differential = 0), wrap512 production bf16kv (hc4 pp2 numbers identical to arbiter), and the
ppl set. The speed gain comes from codegen/scheduling changes on the LOP/DOT2-instantiated paths,
not from numerical differences. Sister variant LOPD2S (+DOT2_SHORT) was **rejected**: its production
depth8192 outputs diverge (max_abs 2.65, expert/token flips) — not parity-clean.

## Gate-repair record (why hc4's rejection was overturned)

The wrap512 production-bf16kv 1e-3 logit tier was never validated against the incumbent: hc4/hc5
were the first runs of that tier, and the hc5 arbiter proved the incumbent itself fails it. The
11-29 L4.2 "bf16 6.88e-4" was `kernel_vs_R1 ppl_rel` on the 1528-item ppl set
(`r8gates/l42/score_bf16kv.json`), not a wrap512 logit tier — no regression occurred; the tier was
simply mis-calibrated relative to the L4.2 precedent. Repaired production-build fidelity gate =
ppl_rel <1% + depth8192 kernel-vs-incumbent differential (zero required for parity disclosure).

## Follow-ups

- Confirmation ABBA (LOPD2 vs fresh w8f ref) staged behind the gga bs_gate battery (watcher pid on
  dusk); relative rows from hc4's clean solo window remain the promotion basis.
- hc4 ledger line for LOPD2/LOPD2S is superseded by this promotion record (hc6).
