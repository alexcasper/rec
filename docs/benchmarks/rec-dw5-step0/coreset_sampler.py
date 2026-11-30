#!/usr/bin/env python3
"""rec-dw5 step-0 coreset sampler (mid-8L bf16 teacher, dusk).

Produces shard_%05d.npz + manifest.json exactly per
docs/benchmarks/rec-dw5-step0-fidelity-coreset-spec.md:
  - uuid5(prompt_text) prompt_id, topk k=16 (ids int32, vals fp16), greedy tokens
  - teacher_hidden omitted (OQ2 default: logits-only KD)
  - sha256 per shard in manifest.json; coreset immutable once round 1 opens

DRY-RUNNABLE PATH ONLY — no GPU work has been executed. The adapter functions
load_teacher() / forward_teacher() must be wired to the lane's mid-8L torch
loader at execution time (same ckpt/bank entry points as scripts/m3_depth_gate.py).

Env: plain e2e-env (torch) — do NOT source rocm LD_LIBRARY_PATH (libzstd lesson).
Preemption: checks --preempt-file at batch boundaries; exits 0 with a partial
manifest so an armed bench window (it17-class) can take the GPU.
"""
import argparse, hashlib, json, os, sys, uuid

import numpy as np

TOPK = 16
BATCH = 8
MAX_POS = 512


def load_teacher(ckpt_dir: str):
    """ADAPTER: return (model, tokenize_fn, detokenize_fn) for the bf16 mid-8L teacher.

    Wire to the lane's mid-8L torch loader (ckpt dir + config as used by
    scripts/m3_depth_gate.py preflight), model dtype bfloat16, eval mode, on
    the device chosen by --device."""
    raise NotImplementedError("wire to lane loader at execution time")


def forward_teacher(model, tok, prompts) -> "list[dict]":
    """ADAPTER: yield per-prompt dicts {tokens: List[int], topk_ids: np.int32[T,16],
    topk_vals: np.float16[T,16]} for greedy decode up to MAX_POS new tokens.

    Implementation notes: batched forward with left padding; at each step take
    logits[:, -1, :], topk over dim -1 (k=16); greedy continuation from the
    first prompt-only forward (tokens = sampled greedy continuation, not the
    prompt). Keep prompt tokens OUT of the stored arrays (continuations only)."""
    raise NotImplementedError("wire to lane loader at execution time")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="JSON list of prompt strings")
    ap.add_argument("--out", required=True, help="coreset output dir")
    ap.add_argument("--ckpt", required=True, help="bf16 mid-8L teacher ckpt dir")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-sample", type=int, default=2500)
    ap.add_argument("--n-heldout", type=int, default=250)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--preempt-file", default="", help="stop cleanly at batch boundary when this file exists")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    prompts = json.load(open(args.prompts))
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(prompts))
    sample_idx = sorted(idx[: args.n_sample])
    heldout_idx = sorted(idx[args.n_sample : args.n_sample + args.n_heldout])

    manifest = {
        "coreset_uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"rec-dw5-coreset-{args.seed}-{args.ckpt}")),
        "created": np.datetime64("now").astype(str).tolist() if False else __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "teacher": {"kind": "mid-8L-bf16", "ckpt": os.path.abspath(args.ckpt), "ckpt_sha_note": "record at execution"},
        "sampler": {"seed": args.seed, "temp_branches": [0.0], "topk": TOPK, "max_pos": MAX_POS,
                    "hidden": "omitted (OQ2 logits-only)"},
        "splits": {"train_n": len(sample_idx), "heldout_n": len(heldout_idx)},
        "shards": [],
    }

    model, tok, detok = load_teacher(args.ckpt)
    shard_i = 0
    for start in range(0, len(sample_idx) + len(heldout_idx), BATCH):
        if args.preempt_file and os.path.exists(args.preempt_file):
            print(f"[preempt] stop-file seen at batch boundary; {shard_i} shards written", flush=True)
            break
        batch_idx = (sample_idx + heldout_idx)[start : start + BATCH]
        if not batch_idx:
            break
        batch_prompts = [prompts[i] for i in batch_idx]
        for p_idx, ptext, out in zip(batch_idx, batch_prompts, forward_teacher(model, tok, batch_prompts)):
            split = "heldout" if p_idx in set(heldout_idx) else "train"
            shard = os.path.join(args.out, f"shard_{shard_i:05d}.npz")
            np.savez_compressed(
                shard,
                prompt=np.array(ptext),
                prompt_id=np.array(str(uuid.uuid5(uuid.NAMESPACE_URL, ptext))),
                split=np.array(split),
                tokens=np.array(out["tokens"], dtype=np.int32),
                topk_ids=out["topk_ids"].astype(np.int32),
                topk_vals=out["topk_vals"].astype(np.float16),
            )
            manifest["shards"].append({"shard": os.path.basename(shard), "sha256": sha256_file(shard),
                                       "split": split, "prompt_id": str(uuid.uuid5(uuid.NAMESPACE_URL, ptext))})
            shard_i += 1
        print(f"[progress] {shard_i} shards", flush=True)

    mpath = os.path.join(args.out, "manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"[done] manifest {mpath} shards={shard_i}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
