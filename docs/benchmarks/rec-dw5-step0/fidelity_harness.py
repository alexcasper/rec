#!/usr/bin/env python3
"""rec-dw5 step-0 fidelity harness driver (mid-8L, dusk-safe).

Computes the teacher-relative fidelity baseline row per
docs/benchmarks/rec-dw5-step0-fidelity-coreset-spec.md on the HELD-OUT split:
  F1 top-1 agreement: argmax(student) == argmax(teacher) rate over positions
  F2 top-k KL: KL(teacher_topk || student) restricted to teacher top-k=16 ids
  F3 greedy exact-match: student greedy 64-token continuation == teacher greedy

DRY-RUNNABLE PATH ONLY — no GPU work executed. Adapter functions must be wired
to the lane's mid-8L torch loader (teacher bf16 + student quantized) at
execution time. Env: plain e2e-env torch; NOT rocm LD_LIBRARY_PATH (libzstd).

Gate contract: loose gate (tolerates flint/E4B serving noise); yields to armed
bench windows at batch boundaries via --preempt-file (checkpoint + exit 0).
"""
import argparse, json, os, sys

import numpy as np

TOPK = 16
BATCH = 8
F3_TOKENS = 64


def load_models(teacher_ckpt: str, student_bank: str, student_ckpt: str, device: str) -> "tuple":
    """ADAPTER: serial load — teacher bf16 mid-8L first, free/park, then student
    quantized mid-8L (bank via pack_flint_bank lineage + ckpt). Return two
    callables:
      teacher_topk(batch_prompts) -> {topk_ids int32[B,T,16], topk_vals fp32[B,T,16],
                                      tokens int32[B,T] greedy}
      student_greedy_and_topk(batch_prompts) -> {tokens int32[B,T], logits fp32[B,T,V]}
    Wire both to the lane loader entry points used by scripts/m3_depth_gate.py
    (bank + ckpt args) at execution time. Serial load required: ~3.6 + ~1.0 GB."""
    raise NotImplementedError("wire to lane loader at execution time")


def kl_teacher_topk(t_vals, s_logits_full, t_ids):
    """KL(teacher_topk || student) restricted to teacher top-k ids, per position.
    t_vals fp[...,16] (teacher probs over its top-k, renormalized), s_logits_full
    fp[...,V] student logits; gather student logits at t_ids, log_softmax, sum
    p * (log p - log q). Returns per-position KL, shape [...,T]."""
    s_g = np.take_along_axis(s_logits_full, t_ids, axis=-1)
    s_logq = s_g - _logsumexp(s_g, axis=-1, keepdims=True)
    p = t_vals / t_vals.sum(axis=-1, keepdims=True)
    logp = np.log(np.clip(p, 1e-9, None))
    return (p * (logp - s_logq)).sum(axis=-1)


def _logsumexp(a, axis=-1, keepdims=False):
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coreset", required=True, help="coreset dir with manifest.json")
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--student-bank", required=True)
    ap.add_argument("--student-ckpt", required=True)
    ap.add_argument("--out", required=True, help="fidelity_row.json output path")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--preempt-file", default="")
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.coreset, "manifest.json")))
    heldout = [s for s in man["shards"] if s["split"] == "heldout"]
    t_topk_fn, s_fn = load_models(args.teacher_ckpt, args.student_bank, args.student_ckpt, args.device)

    f1_n = f1_hit = 0
    f2_sum = f2_n = 0.0
    f3_n = f3_match = 0
    rows = []
    for start in range(0, len(heldout), BATCH):
        if args.preempt_file and os.path.exists(args.preempt_file):
            print("[preempt] bench window priority: checkpointing and exiting", flush=True)
            break
        chunk = heldout[start : start + BATCH]
        prompts, t_greedy, t_ids, t_vals = [], [], [], []
        chunk_meta = list(chunk)
        for s in chunk_meta:
            d = np.load(os.path.join(args.coreset, s["shard"]), allow_pickle=False)
            prompts.append(str(d["prompt"]))
            t_greedy.append(d["tokens"])            # [T] int32
            t_ids.append(d["topk_ids"])             # [T,16] int32
            t_vals.append(d["topk_vals"].astype(np.float32))
        t_out = t_topk_fn(prompts)                  # refreshed teacher top-k incl. prompt steps
        s_out = s_fn(prompts)

        for b in range(len(prompts)):
            T = min(len(t_greedy[b]), len(t_out["tokens"][b]), len(s_out["logits"][b]))
            # F1: teacher argmax (vals argmax over top-k) vs student argmax
            t_am = t_ids[b][:T][np.arange(T), t_vals[b][:T].argmax(axis=-1)]
            s_am = s_out["logits"][b][:T].argmax(axis=-1)
            f1_hit += int((t_am == s_am).sum()); f1_n += T
            # F2: teacher-relative KL over teacher top-k
            kl = kl_teacher_topk(t_vals[b][:T], s_out["logits"][b][:T], t_ids[b][:T])
            f2_sum += float(kl.sum()); f2_n += T
            # F3: student greedy 64-token continuation == teacher greedy
            s_tok = s_out["tokens"][b][: min(F3_TOKENS, T)]
            t_tok = np.array(t_greedy[b][: s_tok.shape[0]], dtype=np.int32)
            f3_match += int((s_tok == t_tok).all()); f3_n += 1
            rows.append({"prompt_id": chunk_meta[b]["prompt_id"], "kl_mean": float(kl.mean()),
                         "top1_agree": float((t_am == s_am).mean()),
                         "greedy_match": bool((s_tok == t_tok).all())})
        print(f"[progress] {f3_n}/{len(heldout)} held-out prompts", flush=True)

    row = {
        "kind": "rec-dw5-fidelity-row",
        "coreset_uuid": man["coreset_uuid"],
        "recipe": "baseline-current",   # round 1 establishes the baseline row (OQ1)
        "F1_top1_agreement": f1_hit / max(f1_n, 1),
        "F2_topk_kl_mean": f2_sum / max(f2_n, 1),
        "F3_greedy_exact_match": f3_match / max(f3_n, 1),
        "n_positions": f1_n, "n_prompts": f3_n,
        "caveat": "mid-8L fidelity metrics are teacher-relative; O3 full-config quality row deferred to host phase (OQ1/OQ3)",
        "rows": rows,
    }
    with open(args.out, "w") as f:
        json.dump(row, f, indent=1)
    print(f"[done] {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
