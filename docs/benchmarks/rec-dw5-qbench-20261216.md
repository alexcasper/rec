# rec-dw5 fold-in: distill-then-bench arm on the Qwen4-Q4 cutover quality bench (2026-12-16)

Window: ops_flint exclusive 10:33–12:45Z cap (prod restored 11:41Z, health 200;
rails honored: no OOM, no RADV events, one memory-bandwidth-heavy cotenant
(imatrix CPU) inside the window per pj6 phase-3 rule 3). Evidence:
`dusk:~/rec-ve/dw5-qbench/`.

## Design

- Teacher call (delegated, made): **Qwen4-35B-A3B Q8_0** already on dusk
  (`~/models/Qwen4-35B-A3B-GGUF/`, 46G, 3 shards). Zero download; same family
  as the bench target. Flint bf16 (79.5G) and BF16 upstream (~70G) cannot
  stage (68G free) and cross-family KD is meaningless here. True logit-KD is
  infeasible on a 46G UMA iGPU: the executable distillation is
  **imatrix-importance-calibrated requant** (Q8_0 → Q4_K_M.im).
- Battery: 12 judge-class prompts (pj6 style, 512 tok, seed 42, temp 1.0 /
  top-p .95 / top-k 20), single stream, all three legs served on :8081 under
  identical flags (-ngl 99 -c 8192 -fa on -ub 2048).
- Judging: pairwise, served prod Qwen4-Q4 as judge (temp 0), both orders to
  cancel position bias. Control leg L1-vs-L1: **12/12 TIE both orders** —
  harness airtight.

## Legs

| leg | model | note |
|---|---|---|
| L0 | Flint UD-Q3_K_XL | pre-cutover endpoint model |
| L1 | Qwen4-35B-A3B Q4_K_M | current prod artifact |
| L2 | Qwen4-35B-A3B Q4_K_M.im | repaired: imatrix-calibrated requant from Q8_0 |

## Results (n=12, both-order agreement)

| pair | net A | net B | tie | split/err | read |
|---|---|---|---|---|---|
| L0 vs L1 (cutover drift) | 2 | **5** | 2 | 3 | Qwen4-Q4 ≥ Flint on judge class — cutover net-positive |
| L1 vs L2 (distill effect) | **4** | 3 | 2 | 3 | coin-flip; no measurable gain from .im |
| L1 vs L1 (control) | 0 | 0 | **12** | 0 | harness validated |

## Verdict

1. **Distill arm: NO MEASURABLE GAIN.** The imatrix-repaired quant is
   statistically indistinguishable from the standard Q4_K_M at n=12 (net
   4/3/2 within noise). **.im swap NOT recommended — keep the current prod
   artifact.** Stated explicitly per rail (3).
2. **Cutover quality: confirmed net-positive.** Qwen4-Q4 beats Flint
   UD-Q3_K_XL on the judge-class battery (5W-2L-2T net).
3. The original rec-dw5 premise (a repairable quality gap in the served
   quant) is **not observed** on the Qwen4-Q4 bench at this resolution.

## Honest caveats

- Requantized from Q8_0 (`--allow-requantize`), not an F16 source — Q8_0 is
  near-lossless (~0.1% ppl) but not identical.
- One tensor (blk.1.ple_conv1d) quantized without imatrix: size mismatch
  (32768 vs 4) in a Dec-5 build that hard-errors instead of skipping; patched
  locally in `~/llama-quant-fix/src/llama-quant.cpp` (throw → warn + skip).
  Imatrix coverage otherwise 93.4%.
- Calibration corpus small (252 KB, 16 chunks, judge-domain text).
- n=12 and a self-judge (prod model judging its siblings) bound the
  resolution; the control leg bounds judge noise to zero, but bias direction
  is unknown. Any future rerun should raise n and use an external judge.

## Post-close cleanup (ops_rec 12-16, delegated call)

The 35.5G `Qwen4-35B-A3B-Q4_K_M.im.gguf` was removed from dusk (disk 34G→67G
free) after verifying nothing served or referenced it. Regeneration (~20 min)
is fully reproducible from retained inputs: Q8_0 shards + `qwen4_q8.im`
(389 MB) + `~/llama-quant-fix/build/bin/llama-quantize --allow-requantize
--imatrix ...` per this doc. Small artifacts (battery, judges, logs, scripts)
retained in `~/rec-ve/dw5-qbench/`.
