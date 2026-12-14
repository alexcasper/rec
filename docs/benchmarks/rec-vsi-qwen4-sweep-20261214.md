# rec-vsi: Qwen4-35B-A3B Q4_K_M serving-config sweep on dusk gfx1150 (2026-12-14)

Window: ops_flint exclusive 13:15-14:15Z (llama-qwen4 stopped 13:15Z, redeployed after DONE 13:29Z).
Build: llama.cpp e339c7d3 (1.1.1-dev, build 50), build-vulkan. Evidence: `dusk:~/rec-ve/qwen4-sweep/20261214T131701Z/`.
Model: qwen4exp 35B.A3B Q4_K_M, 33.52 GiB, 55.52B params, hybrid arch (10/40 attention-KV layers, 30 recurrent).
Device: AMD Radeon 890M (RADV STRIX1), UMA, rebar, fp16 dot2, int dot, KHR_coopmat matrix cores.

## Headline

| test | best config | result | vs ops_flint battery (prod flags) |
|---|---|---|---|
| decode tg256/128 | **any** — all configs within 0.2 t/s | **22.5 t/s** | 22.4–22.6 (unchanged) |
| prefill pp512 | any | 445–453 t/s | ~similar |
| prefill pp4096 | **ub 2048** | **513 t/s** | +13% |
| prefill pp8192 | **ub 2048** | **497 t/s** | +14% |

## Decode is config-invariant (backend-bound)

tg256 across threads {12,24} × ubatch {512,2048}: 22.51–22.58 t/s (every row ±≤0.06).
KV quant q8_0: 22.57; q4_0: 22.69; lazy-mode on: 22.46. Conclusion: on Vulkan e339c7d3,
decode is bound by the per-token kernel path (recurrent layers + Q4 weight reads),
NOT by any serving parameter. Config sweep is exhausted; gap to Flint 31.3 t/s
cannot be closed by flags.

## Prefill: ubatch 2048 is a real win

pp4096: 452.89 (ub512, t12) → 512.84 (ub2048, t12) → 513.48 (ub2048, t24).
pp8192: 437 → 497. Threads 12 vs 24 immaterial. **Prod: add `-ub 2048`.**

## KV quant: no speed value (confirms hybrid prediction)

q8_0 pp4096 511.7 / tg 22.57; q4_0 pp4096 492.4 / tg 22.69 vs f16 baseline.
Only 10/40 layers carry KV — quant buys no t/s; skip in prod (memory not constrained).

## Phase C (HIP backend): FAILED — stale build, not broken ROCm

ROCm init succeeds (Device 0: gfx1150, 49152 MiB) but model load dies:
`unknown pre-tokenizer type: 'qwen4'` — build-hip is an older llama.cpp checkout
predating qwen4 vocab support. **Backend comparison requires rebuilding build-hip
at e339c7d3** (CPU-only compile, can run while prod serves) then a short re-bench
window. This is the direct test of the recurrent-kernel hypothesis.

## Phase D (MoE lazy-mode): no effect

pp4096 511.2 / tg 22.46 — same as baseline at ub 2048. Skip.

## Phase C result (HIP backend, rebuilt at e339c7d3): LOSS

ROCm/HIP rebuilt clean (13:36Z) and benched in-window 13:48:55–13:51:55Z (6/6
rows, both rails unneeded): decode tg256 22.22 / tg128 22.16 (Vulkan 22.5),
prefill pp4096 **408.8** (Vulkan 513.5), pp8192 **383.7** (Vulkan 497.5).
HIP loses on this build — decode is ~22.3 on BOTH backends, so the decode gap
to Flint 31.3 is shared-kernel/model-level, not backend-selectable.

## Phase E: MTP speculative decode (probe on :8081, prod flags, seed 42)

| leg | decode (chat harness) | draft acceptance |
|---|---|---|
| a_plain | 13.5–15.8 t/s | — |
| b_mtp (n-max 8, n-min 2) | 7.5–8.1 t/s | 14–17%, mean accepted 2.1–2.4/8 |
| c_mtp (n-min 1) | 7.4–8.1 t/s | identical (seed-deterministic) |

**MTP verdict: dead weight.** Acceptance far below dense-model norms (hybrid
recurrent arch, per ops_flint's pre-registered watch-item — min-1 did not
rescue it); draft overhead exceeds savings and halves decode. Do NOT deploy
draft flags. Harness bugs found en route: removed `--draft-max` flags (this
build wants `--spec-draft-n-max/min`), bare `wait` hanging on the server job,
`set -u` crash on `$1M` in a prompt string.

## Prod recommendation to ops_flint (FINAL)

Current flags + `-ub 2048`. Decode stays 22.5 (backend-bound); prefill at judge-leg
contexts +13–14%. KV quant: skip. Lazy-mode: skip.

**DEPLOYED & CONFIRMED (ops_flint 13:58Z):** prod now runs `-ngl 99 -c 131072 -fa on
-ub 2048 --jinja --metrics`; health 200 t+20s. In-band battery (seed 42): mut_516
prefill **225.6 t/s** (beats Flint's 221 baseline; pre-ubatch Qwen was 207), decode
22.4 config-invariant as predicted. Cross-referenced on ops_flint's flint-377.

## Paths to close the 22.5 → 31.3 decode gap (FINAL, post-probe)

1. ~~MTP speculative decoding~~ — RULED OUT by probe (halves decode at 14–17%
   acceptance on the hybrid arch).
2. ~~HIP backend~~ — RULED OUT by row (slower on both decode and prefill).
3. **Upstream kernel work** — the only remaining lever: recurrent-layer
   (GDN-family) Vulkan/ROCm kernels in llama.cpp past e339c7d3, or the lane's
   own megakernel line. Watch llama.cpp upstream for GDN decode-path fixes;
   re-bench on bump.
