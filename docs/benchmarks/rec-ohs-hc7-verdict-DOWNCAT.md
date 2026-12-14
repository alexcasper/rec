# rec-ohs hill-climb: hc7 verdict — DOWNCAT gates-pass both-tier batch win but confirmation SPLIT; NOT promoted (2026-12-03)

## Run-of-record unchanged

**LOPD2 remains run-of-record** (hc6 promotion). DOWNCAT is retained in the candidate pool as a
Pareto peer, not promoted.

## hc7 batch (dusk hc7-20261203T084754Z, 08:48–09:31Z, all cotenants down, quiet GPU)

Base = LOPD2 (`~/rec-ve/i8/hc4-20261203T043411Z/LOPD2.so`). 12/12 stable pairs every arm.

| build | short tok/s | ctx8192 tok/s | verdict |
|---|---|---|---|
| BASE (LOPD2) | 188.42 | 32.12 | — |
| ACTX | 179.65 (−4.7%) | 31.15 (−3.0%) | REJECTED — loses both tiers |
| OSPLIT | 180.02 (−4.5%) | 31.77 (−1.1%) | REJECTED — loses both tiers |
| **DOWNCAT** | **194.45 (+3.2%)** | **33.60 (+4.6%)** | both-tier batch win — to confirmation |

Gates for DOWNCAT (repaired protocol): pp2 wrap512 fp32kv PASS (last_rel 1.09e-6, step_max
1.50e-6); pp2 wrap512 fp32_bf16kv PASS (1.54e-4 ≤ 1e-3, step_max 1.81e-4); ppl_rel +0.0053%
(ppl_ref 177710.2872) PASS. OSPLIT also passed all gates (fp32kv 1.25e-6, bf16kv 1.55e-4, ppl
+0.0000%) but lost on speed in both tiers.

## Clean-solo confirmation (dusk hc7conf-20261203T093825Z, 09:38–09:45Z, all cotenants down)

Fresh LOPD2 ref arm vs DOWNCAT, ABBA, 12/12 stable pairs both builds:

| build | short tok/s | ctx8192 tok/s |
|---|---|---|
| LOPD2 (fresh ref) | 184.52 | 31.91 |
| **DOWNCAT** | 185.88 (+0.74%) | 31.85 (−0.19%) |

## Verdict: NOT promoted

The hc6 promotion standard is a second independent clean-solo **both-tier** win. The confirmation
is a split (+0.74% short / −0.19% ctx8192) — the ctx gain does not reproduce. Window variance is
larger than the confirmation deltas: LOPD2 short across clean-solo windows ranges 184.52–190.88,
ctx 31.53–33.19, so DOWNCAT's in-batch +4.6% ctx is indistinguishable from window luck at this
sample size. DOWNCAT stays in the pool; hc8 mutates from LOPD2 and may re-draw DOWNCAT-descended
candidates. If DOWNCAT-lineage wins both tiers again in a future batch, it needs a fresh
clean-solo both-tier confirmation to promote.
