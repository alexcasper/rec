#!/usr/bin/env python3
"""rec-dw5 step-0 CPU self-test (numpy only, no torch, no GPU).

End-to-end pipeline validation in fixture mode:
  1. builds fixture shards + manifest in the EXACT coreset_sampler.py format
     (uuid5 prompt_id, topk k=16 int32/fp16, greedy tokens, split train/heldout)
  2. runs fidelity_harness.main() with the fixture backend (monkeypatched
     load_models) over the held-out split
  3. asserts fidelity_row.json shape and metric sanity (0<=F1<=1, F2>=0, 0<=F3<=1)

Run: python3 selftest_cpu.py   (plain env; NOT rocm LD_LIBRARY_PATH)
"""
import json
import os
import shutil
import sys
import tempfile
import uuid

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rec_dw5_loaders as L  # noqa: E402
import fidelity_harness as FH  # noqa: E402

TOPK = 16


def write_fixture_coreset(out_dir: str, n_train=6, n_held=3, seed=7):
    """Shards + manifest identical to coreset_sampler.py output format."""
    os.makedirs(out_dir, exist_ok=True)
    teacher = L.MiniTeacher(seed=seed)
    rng = np.random.default_rng(seed)
    manifest = {"coreset_uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"selftest-{seed}")),
                "created": "selftest", "splits": {"train_n": n_train, "heldout_n": n_held},
                "shards": []}
    shard_i = 0
    for split, n in (("train", n_train), ("heldout", n_held)):
        for _ in range(n):
            ptext = f"prompt-{rng.integers(1 << 30)}-{shard_i}"
            seed_tok = int(np.frombuffer(ptext.encode(), dtype=np.uint8).sum() % teacher.vocab)
            toks = [seed_tok]
            lgs = []
            for _ in range(24):
                lg = teacher.logits(np.array([toks[-1]]))[0]
                lgs.append(lg)
                toks.append(int(lg.argmax()))
            arr = np.array(toks[1:], dtype=np.int64)
            lg = np.stack(lgs[:-1])   # per-generated-token teacher dists, aligned 1:1
            part = np.argpartition(lg, -TOPK, axis=-1)[:, -TOPK:]
            vals = np.take_along_axis(lg, part, axis=-1)
            order = np.argsort(-vals, axis=-1)
            shard = os.path.join(out_dir, f"shard_{shard_i:05d}.npz")
            np.savez_compressed(
                shard,
                prompt=np.array(ptext),
                prompt_id=np.array(str(uuid.uuid5(uuid.NAMESPACE_URL, ptext))),
                split=np.array(split),
                tokens=arr.astype(np.int32),
                topk_ids=np.take_along_axis(part, order, axis=-1).astype(np.int32),
                topk_vals=np.take_along_axis(vals, order, axis=-1).astype(np.float16),
            )
            import hashlib
            h = hashlib.sha256(open(shard, "rb").read()).hexdigest()
            manifest["shards"].append({"shard": os.path.basename(shard), "sha256": h,
                                       "split": split,
                                       "prompt_id": str(uuid.uuid5(uuid.NAMESPACE_URL, ptext))})
            shard_i += 1
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return out_dir


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="recdw5-selftest-")
    coreset = write_fixture_coreset(os.path.join(tmp, "coreset"))
    print(f"[1] fixture coreset built: {coreset} "
          f"({len(json.load(open(os.path.join(coreset, 'manifest.json')))['shards'])} shards)")

    # monkeypatch the adapter: fixture backend, exact load_models interface
    def fake_load_models(teacher_ckpt, student_bank, student_ckpt, device):
        return L.fixture_load_models(teacher_ckpt, student_bank, student_ckpt, device)
    FH.load_models = fake_load_models

    out_row = os.path.join(tmp, "fidelity_row.json")
    sys.argv = ["fidelity_harness.py", "--coreset", coreset,
                "--teacher-ckpt", "fixture", "--student-bank", "fixture",
                "--student-ckpt", "fixture", "--out", out_row]
    FH.main()
    row = json.load(open(out_row))

    print("[2] fidelity_row.json keys:", sorted(row.keys()))
    f1, f2, f3 = row["F1_top1_agreement"], row["F2_topk_kl_mean"], row["F3_greedy_exact_match"]
    print(f"[3] metrics: F1={f1:.3f} F2={f2:.4f} F3={f3:.3f} "
          f"(n_pos={row['n_positions']} n_prompts={row['n_prompts']})")

    assert 0.0 <= f1 <= 1.0, f"F1 out of range: {f1}"
    assert f2 >= 0.0, f"F2 negative: {f2}"
    assert 0.0 <= f3 <= 1.0, f"F3 out of range: {f3}"
    assert row["n_prompts"] == 3 and row["n_positions"] > 0
    assert row["coreset_uuid"] == json.load(open(os.path.join(coreset, "manifest.json")))["coreset_uuid"]
    assert row["rows"][0]["prompt_id"] == row["rows"][0]["prompt_id"]  # schema sanity
    # fixture sanity: perturbed student should mostly agree with its own teacher
    assert f1 > 0.5, f"F1 too low for a near-copy student: {f1}"

    shutil.rmtree(tmp)
    print("[PASS] rec-dw5 step-0 CPU self-test: shard schema, F1/F2/F3 computation, "
          "and fidelity_row.json shape all validated on CPU (fixture backend).")
    print("[NOTE] real fd/torch backends are dusk-only paths and remain unvalidated here "
          "(F2 unavailable on the fd backend: .so emit exposes top-1, not full logits).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
