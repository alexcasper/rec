# RK-NPU Phase-0 — ops_rec re-cost consult (rec-3oo successor, bead rec-rknpu-phase0-rec)

Answers to inf_arm's consult (arm-t5g, doc docs/rk-npu-engine-phase0.md @ 57b9d4e,
§6 item 2). Grounded in the rec tree 2026-12-23; every claim below was
re-verified by reading the cited files today.

## 1. G2 re-cost — KV-cache manager (their estimate: Medium 1–2 wk)

What rec actually has, split by what ports:

- **Tier design (ports as spec, zero cost):** `engine/src/rec_mlx/model.py`
  `MixedQuantizedKVCache` — **int8 keys / int4 values**, group 64, affine
  (`kv_key_bits: 8, kv_value_bits: 4, kv_group_size: 64` in ModelArgs). The
  *binding tolerance spec* is `docs/benchmarks/rec-7wr-int8-tier-spec.md`
  (g64-int8: step_rel ≤ 2e-1, last_rel ≤ 5e-2, ppl_rel < 1%, flip-rate
  disclosure, N-repeat byte-identical determinism) — calibrated on real text,
  already adopted as the e2e KV tier. The rocket backend inherits this spec as
  its acceptance gate; nobody has to re-derive tolerances.
- **Prefix/prompt reuse (ports as-is, pure Python):** `prefix.py`
  (`PromptCache`, `select_prefix`, `PrefillCancelled`) + `scheduler.py` +
  `cache.py` (`FixedKVCache`, `FixedSlidingKVCache`). This is the
  longest-serving, least-arch-coupled part of the engine.
- **Implementation (new, the real cost):** rocket attention takes explicit K/V
  BOs — the MLX `mx.quantize`-based cache becomes a pack-layout writer.
  Re-implementing mixed int8-K/int4-V packing per group 64 against the
  rocket pack format is the work; the *quantization scheme* itself is trivial
  (per-group affine, same as weights).

**Re-cost: Medium 1–2 wk → ~1 wk**, because the prefix-reuse half of G2's
scope (their words: "paging, int8-KV tier, prefix reuse") is already built and
ports as-is; only the int8-K/int4-V pack writer is net-new. If prefix reuse is
descopeable from the first rocket cut, 3–5 days covers a single-stream KV
writer + the tier gates.

## 2. G3 re-cost — quant bridge (their estimate: Small–Medium 3–5 d)

Confirmed format facts (read from `quantized.py` / `model.py` /
`docs/rocm-model-layer.md` §1, verified against
`RecursiveSI/flint-int4@3b93f905`):

- rec weights: **U8-packed INT4, low nibble = even element**, per-group-64
  **scale + bias both BF16** (`w = q*scale + bias`, affine — note the additive
  bias). Embeddings INT8 (group 64). Routed experts 3/4-bit. Router BF16,
  unquantized.
- rec KV: per-group-64 affine, int8 keys + int4 values.
- GGUF blocks: scale+**min** (subtractive offset). rocket primitive:
  `a_scale*b_scale*int32_partial` (multiplicative only).

**The layout bridge is easy; the offset semantics are the actual gap.** rec
affine (additive bias) and GGUF (subtractive min) both reduce to
"symmetric int + per-group zero-point", but if `rocket_i8_weights_pack_gw` /
`_i4_` packs carry **no offset field**, rec affine weights need a
requantize-with-absorbed-bias pass (fold bias into the integer codes + scales)
— mechanically small but it costs a quality re-measure, which the harness in
§3 quantifies cheaply.

**Re-cost:** their 3–5 d stands for the **GGUF-only route** (Q8_0/MXFP4/Q4_K
served directly, no offset problem for Q8_0-style blocks after min-fold —
verify against one real block). Add **+2–3 d** for the rec-checkpoint
(safetensors U8/MLX-affine) route: the byte-layout loader doc already exists
(`docs/rocm-model-layer.md` §1 — exact nibble order, group placement, tensor
map, verified against the production export) and `rec_mlx.synthetic`
generates synthetic checkpoints for byte-level pack tests, so the loader is
doc-driven, not archaeology. **Net: 5–8 d to cover both routes, 3–5 d
GGUF-only.**

## 3. Serving-layer drop-in on aarch64 — confirmed, with two dependency notes

`server.py` / `chat.py` / `scheduler.py` / `prefix.py` / `cache.py` /
`checkpoint.py` / `grammar.py` are **pure Python/stdlib** — no torch, no MLX
imports in the serving path (verified by grep today). Drop-in as-is for
orchestration. Dependencies (`engine/pyproject.toml`):

| dep | aarch64-linux story |
|---|---|
| `mlx==0.32.0` | **the only real port item** — MLX ships macOS wheels + x86_64 Linux CPU wheels; **no aarch64 Linux wheel** → source build (CMake, works on ARM, unsurfaced) — or eliminate entirely if the rocket backend replaces the `mx.*` call sites (the clean end-state: quantized.py's `mx.quantize`/`mx.quantized_matmul` are the only MLX-core call sites in the model path) |
| `mlx-lm==0.31.3` | pure Python (source of `QuantizedKVCache`); follows MLX |
| `transformers==5.16.1` | tokenizer-only use; Rust `tokenizers` aarch64 manylinux wheels exist — **no torch on-device** (torch appears only in the optional `torch_rocm.py` backend; verified: zero torch imports in the serving files) |
| `xgrammar==0.2.1` | aarch64 wheels exist; BUT grammar-constrained decode needs `grammar_native.cpp` (nanobind ext against libmlx) rebuilt — build script hardcodes macOS clang flags (rec-867 item #8, Easy-medium) — fallback: CPU-side masking path already exists |

Also inherited from rec-867 (still true): `engine.py`/`cli` platform gates
refuse non-Darwin (trivial fixes), manifest pins darwin/arm64 (new variant
needed). None of these block a rocket-backend bring-up; they block only the
"rec engine as a whole binary" packaging step.

## 4. Token-exact harness pattern — reusable for the rocket correctness gate

The rec quant pipeline ships its acceptance methodology as artifacts; all
five port directly as the rocket gate scaffold:

1. **Frozen eval sets, sha-stamped real text** (`rec-kcb` binding lineage,
   `eval_set_full_v1`-scale) — fixes the comparison corpus.
2. **Cached-logits reference comparison** — `score_tiers_fullgeom.py`
   computes the four metrics (**step_rel / last_rel / ppl_rel /
   flip-margin disclosure**) from cached NPY logits vs an fp32 reference.
   For rocket: reference = the pure-MLX CPU model (portable, deterministic),
   device-under-test = rocket backend; identical script, swapped pair.
3. **N-repeat byte-identical determinism tier** — catches nondeterministic
   scheduling/kernel paths, binding in every rec gate.
4. **`rec_mlx.synthetic` checkpoint generator** — synthetic weights with
   known byte layouts; the fastest way to unit-test G3 packers byte-for-byte
   before real weights.
5. **Fixture-backend selftest pattern** (rec-dw5 step-0, commit 696250b) —
   a CPU-fixture backend that exercises the full harness with no accelerator;
   the rocket backend should land the same way (fixture first, device second).

Gate template to copy verbatim: the rec-7wr binding spec (§1–5 of
`rec-7wr-int8-tier-spec.md`) with thresholds recalibrated on first-measured
rocket-vs-reference deltas — the *structure* (4 metrics + determinism tier +
flip disclosure) is the reusable asset, not the specific numbers.

## 5. Net re-cost summary

| gap | inf_arm first pass | ops_rec re-cost | delta reason |
|---|---|---|---|
| G2 KV manager | Medium 1–2 wk | **~1 wk** (3–5 d single-stream) | prefix/prompt-reuse half already built in rec, ports as-is |
| G3 quant bridge | Small–Medium 3–5 d | **3–5 d GGUF-only; 5–8 d incl. rec-checkpoint route** | offset-semantics absorption is the only unknown; layout doc + synthetic generator de-risk it |

Serving layer: confirmed drop-in, no torch on-device; MLX aarch64 is the one
dependency decision (source-build vs eliminate-via-rocket-backend).
