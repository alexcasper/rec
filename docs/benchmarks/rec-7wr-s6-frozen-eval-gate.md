# rec-7wr — g64-int8 KV tier: quality gate, validation, and adoption (2026-12-07)

## What this is

The rec engine on the AMD (ROCm/dusk) port stores its attention KV cache either as raw fp32
(default, byte-exact) or in the **g64-int8** scheme: each 64-element half of every cache row is
quantized to int8 with its own absmax/127 scale (two scales per row-slot). This halves the KV
bytes that fp16 would use and cuts fp32 KV by ~3.7×, which is what makes very long contexts
possible on a 48 GiB card.

This document records the day the g64-int8 kernel finally passed its quality gate, how we know
the kernel is correct, and alex's adoption ruling.

## Verdict

**Gate PASSED, tier ADOPTED.** On the frozen evaluation set (8 sequences × 192 tokens from
`qgate/eval_set_full_v1.json`, 1528 predictions, teacher-forced), the g64-int8 kernel scores
pooled perplexity **3.3119 vs 3.2803 for the fp32 reference — +0.96%, inside the <1% primary
gate**. The margin is thin (0.04% headroom) and is disclosed as such. alex adopted tier A
(g64-int8 as the shipped KV tier) on this evidence via Bedivere the same day ("1 A — this
sounds great").

## How the numbers were produced

Two independent passes over exactly the same token sequences, compared per position:

| pass | where | pooled ppl | vs reference |
|---|---|---|---|
| torch fp32 reference | dawn CPU (thread-capped) | 3.2803 | — |
| kernel fp32 KV (mode-0 control) | dusk GPU | 3.2857 | +0.16% (pipeline check: clean) |
| kernel g64-int8 (mode 3) | dusk GPU | 3.3119 | **+0.96% — PASS** |

The fp32-KV control matters: it shows the harness itself (driver, session, logit capture,
teacher-forcing protocol) agrees with the torch reference before any quantization is involved.
Only the difference on top of that is attributable to int8.

Per-sequence perplexity (int8 / fp32-KV / torch): gettysburg 1.405/1.373/1.354 ·
moby_dick 1.464/1.465/1.450 · pride_prejudice 1.866/1.883/1.862 · constitution 1.771/1.716/1.710 ·
python_code 1.652/1.643/1.645 · gpu_tech 30.95/29.79/31.01 · math_text 3.399/3.410/3.374 ·
dialogue 12.26/12.52/12.45.

**Argmax flips:** 41 of 1528 positions (2.68%) where int8 picks a different top token than fp32.
All 41 int8 picks sit inside the fp32 top-8; the log-probability gap is median 0.284
(min 0.009, max 1.594) — near-ties, none decisive. Disclosed per the tier spec, not gated.

## Why we trust the kernel (the dump-verification chain)

Earlier the same day the kernel looked catastrophically broken. Two things resolved it:

1. **The "failure" was a broken metric, not a broken kernel.** The first scorer evaluated the
   fp32 reference's loss at the *kernel's own* generated tokens. Once the two trajectories
   diverge (first argmax flip), that comparison is meaningless — it even produced impossible
   perplexities below 1.0, which is mathematically impossible for normalized logits and was the
   tell. All quality comparisons now use teacher-forced scoring on frozen token sets.

2. **The kernel was then proven exact by direct instrumentation.** An instrumented build dumped
   the KV cache, scales, queries, and attention outputs for two decode positions across all 49
   layers. On the CPU we re-derived everything from those dumps:
   - int8 cache values dequantize back to the fp32 sources at the 1/256 quantization floor
     (relative error 0.0039) for every layer, K and V;
   - the full per-head attention recomputed from the kernel's own quantized cache matches the
     kernel's attention output to **0.0000 residual** — quantization, scale fold, online
     softmax, and V accumulation are all exactly right;
   - a runtime marker proved the 1-warp-per-head site is the only attention path that executes,
     so the earlier per-site fold patches (some dead code) were irrelevant to behavior.

The one real kernel bug found this way: the per-half K scale was folded **after** the
cross-lane reduction, leaving the score non-uniform across lanes and corrupting the online
softmax. The fix folds each lane's partial by its own half's scale *before* the reduction.
The fp32 (mode-0) path is byte-identical to the unpatched control build, so nothing else moved.

## Payoff (why the tier exists)

- KV memory at 131k context: **1.88 GiB vs 7.07 GiB fp32 — 3.7× reduction** (bf16 would be 3.53).
- Extended-context ceiling on the 48 GiB envelope (18.5 GiB weights): **1,796,276 tokens vs
  476,194** for fp32 KV.
- Speed (S4-G64 run): 40.26 tok/s short row, 22.27 tok/s at ctx512 — unchanged-or-better versus
  the 12-04 per-row-int8 rows (39.57/24.51; cross-build caveat noted on the bead).

## Artifacts

- Kernel source of record: `/tmp/fmm_g64.hip` → dusk `~/rec-ve/g64-build/flint_mid_megakernel.hip`,
  built `flint_full_g64.so` (sha256 30c908b6…); patch vs origin in
  `docs/benchmarks/rec-7wr-g64-int8-kernel.patch` (this repo).
- Gate evidence: dusk `~/rec-ve/s6-ppl/20261207T133014Z/`; scripts `~/rec-ve/s6_ppl.py`,
  `~/rec-ve/s6_ppl.sh`; dawn side `r2emit/s6_ref_fp32.py` → `r2emit/s6_ref_fp32.npz`;
  kernel npz `r2emit/s6/ppl_{int8kv,fp32kv}.npz`.
- Instrumentation chain (same-day): dusk `~/rec-ve/s4-middump/20261207T103705Z` and
  `.../20261207T104039Z` (site markers + full KV-cache dump, stride 23952).
- Tier spec: `docs/benchmarks/rec-7wr-int8-tier-spec.md` (this repo).
- Bead: `rec-7wr` (full dated decision/verdict chain), sub-bead `rec-7wr.1` closed (SuperAssembler
  fragment trial, delivered to ops_sunny).

## Ruling

alex, 2026-12-07 via Bedivere, replying to the A/B/C decision support: **"1 A — this sounds
great"** → g64-int8 adopted as the shipped e2e KV tier, fp32 KV remains the byte-exact control,
bf16 rung not needed.
