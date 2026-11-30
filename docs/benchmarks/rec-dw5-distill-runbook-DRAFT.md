# rec-dw5 DRAFT runbook — bf16-teacher distillation of the INT4 affine quant (quality play)

Status: DRAFT (scoping, 11-28, w17:pQ). Alex ruling: un-parked; Eureka-style recipe search +
offline distillation on a self-sampled coreset, 16-bit teacher, targeting the O3 quality row.
No benches run under this draft; it17 ABBA owns GPU slots when armed.

## 1. Teacher-residency memory budget (the binding constraint)

- dusk board: 46 GB total / ~30 GB available (flint :8080 + E4B :8090 resident, never paused).
- Full-config 4-bit affine bank = 21.02 GiB measured (rec-7oc). bf16 16-bit equivalent ≈
  21.02 × (16/4.25) ≈ **~79 GB — CANNOT reside on dusk**. Full-config teacher inference on dusk
  requires layer-streaming from CPU/disk (slow, ~layer-serial) or a larger host (albion-class).
- Mid-8L: bank 967 MB → bf16 teacher ≈ **~3.6 GB — fits comfortably** alongside the student
  bank, KV, and activations (budget: teacher 3.6 + student 1.0 + KV/act ~2 + torch ctx ~3 ≈
  ~10 GB peak, well under 30 avail).
- DECISION FORCED: distillation increments start at **mid-8L scale on dusk GPU**; full-config
  distillation is a separate later increment gated on a host that can hold the bf16 teacher
  (or a streamed-teacher pipeline — slower, needs its own design). Do not attempt full-config
  teacher residency on dusk (rec-u9q launch discipline still applies to kernel drivers).

## 2. Coreset self-sampling (per ruling: self-sampled with the 16-bit teacher)

- Prompt pool: standard eval set prompts + held-out slice of the qgate eval lineage
  (eval_set_full_v1 lineage) + a fixed diverse prompt seed set (record hash of pool).
- Sample from the bf16 mid-8L teacher: greedy + temp-1.0 branches; retain per-token top-k
  logits (k≈16) + final hidden states for the KD loss. Store as compressed shards
  (npz/zstd), one shard per prompt; target coreset ~2-5k prompts for a first round.
- Hash-pin the coreset (manifest with sha256 per shard) so recipe-search rounds are comparable.

## 3. Eureka-style recipe-search loop

Recipe = quantizer parameters over the affine INT4 layout (per-tensor/group-of-64): scale
clip percentiles, per-group scale epsilon, bias correction on/off, per-tensor overrides within
INT4-affine-only constraint (alex: single format, no mixed bits, no Q3 tricks).

Loop:
1. PROPOSE recipe r_i (mutate from current best: clip percentile, bias-correction set, layer
   subset exceptions within INT4).
2. QUANTIZE: build bank r_i (pack_flint_bank lineage, mid-8L — minutes, CPU-able).
3. DISTILL (offline): train quantized student against cached teacher logits/top-k on the
   coreset (KD loss: CE to teacher soft targets + optional hidden-state MSE on lm_head input);
   small LR, few epochs, checkpoints per epoch.
4. EVAL: standard eval set quality row (ppl + top-1, same harness as rec-21a/rec-0v1 gates).
5. SELECT: keep recipe if eval improves the current best (O3-row distance); else discard.
   Mutate around the survivor. Budget: ~5-10 recipes per round; each round = 1 quantize +
   1 short distill + 1 eval.

## 4. GPU-window contract (vs rec-muy benches)

- Distill/train windows are LONG (minutes-hours); kernel ABBA windows are ~5-15 min and
  quiet-gated. Priority rule: an armed bench window (it17-class) preempts training at epoch
  boundaries — trainer must checkpoint per epoch and exit cleanly on a preemption flag.
- Training itself does not need the strict idle gate (it tolerates flint/E4B serving noise);
  bench windows keep the strict gate. Never pause flint :8080 / E4B :8090.
- Sequence: it17 verdict first (bench slot), then training windows fill the gaps.

## 5. Gates (no promotion without them)

- Quality: standard eval set — ppl delta vs current 4-bit recipe must be negative and
  top-1 >= current recipe; O3 quality row is the target metric.
- Perf non-regression: distilled bank must decode within ~2% of the current recipe tok/s
  (same layout, same kernel path — layout unchanged, so expectation is parity; verify).
- Determinism/correctness battery unchanged for any kernel-side change (none expected here).

## Open questions

- OQ1: does the standard eval set have a mid-8L reference row for the CURRENT recipe to
  diff against (else first run establishes the baseline row)?
- OQ2: KD loss shape — logits-only (cheap) vs +hidden-state MSE (needs teacher hidden dump
  in the coreset; larger shards). Default: logits-only round 1.
- OQ3: full-config phase host — defer until mid-scale loop proves eval gains.
