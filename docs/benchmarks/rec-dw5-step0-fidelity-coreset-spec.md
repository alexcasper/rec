# rec-dw5 step-0 spec — fidelity harness + coreset manifest (DRAFT, 11-28, w17:pQ)

Companion to rec-dw5-distill-runbook-DRAFT.md. No GPU work run under this spec; it17 owns
slots when armed.

## OQ1 resolved: mid-8L quality reference row

- The standard eval set lineage (eval_set_full_v1) has NO meaningful mid-8L quality reference
  row for the current recipe: rec-21a-cpu-gonogo established that the top-1 gate "can't be
  judged at mid" (mid-8L ppl ~1.8e5, near-flat distributions); existing quality rows
  (ppl/top-1 vs torch fp32-A, n=1528) are full-config rows (rec-21a gates 2026-11-27).
- Full-config launches on dusk are banned (rec-u9q), so O3-row judgment happens on a host that
  can hold the full config; dusk increments use TEACHER-RELATIVE fidelity metrics instead.
- Therefore: **round 1 establishes the mid-8L fidelity baseline row** for the current recipe
  (there is no prior row to diff against). Recorded as the OQ1 answer.

## Step-0 fidelity harness (mid-8L, dusk-safe)

Metrics on a held-out slice of the coreset (never trained on):
- F1 top-1 agreement: argmax(student) == argmax(teacher) rate over sampled positions.
- F2 top-1 teacher-relative logit KL: KL(teacher top-k || student) over the top-k=16 cache.
- F3 sequence-level: exact-match rate of greedy decode student vs teacher over 64-token
  continuations (the rec-0v1-style token-exact discipline, teacher-relative).
Baseline row = current (undistilled) recipe's F1/F2/F3 on the held-out slice; every recipe
round reports deltas vs this row. Acceptance for a recipe round: F1/F3 improve at equal or
better F2, and full-config O3-row judgment deferred to the host phase.

Harness shape: one driver script (torch, plain e2e-env — NOT rocm LD_LIBRARY_PATH, the
libzstd lesson), teacher bf16 mid-8L + student quantized mid-8L loaded serially (both fit:
~3.6 + ~1.0 GB), batches of 8, positions capped 512 for step-0. Runs under the loose gate
(tolerates flint/E4B serving noise); yields to armed bench windows at batch boundaries.

## Coreset sampling manifest spec

Per prompt shard (`shard_%05d.npz`):
- `prompt_id` (uuid5 of prompt text), `prompt` (utf-8), `meta` (source pool: eval-set /
  held-out-seed / diverse-seed + provenance hash).
- Teacher outputs: `tokens` (greedy), `topk_ids`, `topk_vals` (k=16, float16), per-step.
- `teacher_hidden` OMITTED in round 1 (OQ2 default: logits-only KD).
Manifest `manifest.json`: coreset uuid, creation date, teacher id (mid-8L bf16, ckpt hash),
sampler params (temp branches, seeds), shard list with sha256 each, total positions.
Coreset is IMMUTABLE once round 1 opens — recipe-search rounds must all evaluate against the
same manifest; changes require a new coreset uuid (comparability rule).

Round-1 sizing: 2,500 prompts sampled + 250 held-out (10%) for the fidelity harness.

## Sequencing

No GPU work until it17 ABBA resolves. Step-0 = coreset sampling + fidelity baseline row
(dusk, loose gate, ~1-2 h); then recipe rounds fill bench-free gaps per the runbook contract.
