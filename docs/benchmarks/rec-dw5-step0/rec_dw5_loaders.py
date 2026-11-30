"""rec-dw5 step-0 loaders: m3_depth_gate-lineage wiring + CPU fixtures.

Real backends (dusk only):
  - teacher_via_torch: bf16 mid-8L teacher via the rec_mlx engine package
    (ENGINE_SRC, default /home/dusk/rec-ve/gepa/h/engine/src on dusk).
  - student_via_fd: quantized student through flint_full_driver (FLINT_DRV_DIR,
    default /home/dusk/rec-ve/i8/h/engine/native/megakernel_hip) — the exact
    m3_depth_gate lineage: fd.open_bank -> fd.create_session -> emit.
    LIMITATION: the .so emit path exposes greedy tokens + top-1, NOT full
    logits, so F2 (top-k KL) is unavailable on the fd backend and is recorded
    as None; F2 validates on the fixture backend / a future torch student path.

CPU fixtures (numpy, no torch): MiniTeacher/MiniStudent over vocab V=64 so the
whole pipeline (shard schema, F1/F2/F3, fidelity_row.json) validates locally.
"""
import json
import os
import sys

import numpy as np

TOPK = 16
VOCAB_FIXTURE = 64

ENGINE_SRC = os.environ.get("ENGINE_SRC", "/home/dusk/rec-ve/gepa/h/engine/src")
FLINT_DRV_DIR = os.environ.get("FLINT_DRV_DIR", "/home/dusk/rec-ve/i8/h/engine/native/megakernel_hip")


class MiniTeacher:
    """Deterministic numpy 'teacher': logits from a fixed random projection of a
    seeded token-state, so top-k/argmax are stable across calls."""

    def __init__(self, seed: int = 7, vocab: int = VOCAB_FIXTURE):
        self.vocab = vocab
        rng = np.random.default_rng(seed)
        self.w = rng.standard_normal((vocab, vocab)).astype(np.float32) * 3.0

    def logits(self, tokens) -> np.ndarray:  # tokens: array-like of ints
        # logits[t] = W[tokens[t]] + drift (next-token convention)
        arr = np.asarray(tokens, dtype=np.int64)
        return self.w[arr] + (0.01 * np.arange(len(arr)))[:, None].astype(np.float32)


class MiniStudent:
    """Perturbed copy of the teacher (fixed seed) — agrees often, not always."""

    def __init__(self, teacher: MiniTeacher, seed: int = 11):
        rng = np.random.default_rng(seed)
        self.w = teacher.w + rng.standard_normal(teacher.w.shape).astype(np.float32) * 0.05
        self.vocab = teacher.vocab

    def logits(self, tokens) -> np.ndarray:  # tokens: array-like of ints
        arr = np.asarray(tokens, dtype=np.int64)
        return self.w[arr] + (0.01 * np.arange(len(arr)))[:, None].astype(np.float32)


def teacher_via_torch(ckpt_dir: str, device: str = "cuda:0"):
    """REAL (dusk): bf16 mid-8L teacher. Returns topk_fn(prompts) -> dict with
    topk_ids/topk_vals/tokens per prompt, mirroring the shard schema."""
    if not os.path.isdir(ENGINE_SRC):
        raise SystemExit(f"engine src not found at {ENGINE_SRC}: teacher torch path is dusk-only")
    sys.path.insert(0, ENGINE_SRC)
    import torch  # type: ignore[import-not-found]  # dusk e2e-env provides torch

    from rec_mlx.model import FlintForCausalLM  # type: ignore[import-not-found]  # verify name on first dusk run

    tok_dir = os.path.join(os.path.dirname(ckpt_dir.rstrip("/")), "mid-prod")
    sd = torch.load(os.path.join(ckpt_dir, "model.safetensors"), map_location="cpu")
    model = FlintForCausalLM(len(sd) and None or None)  # cfg wired at execution
    raise SystemExit("teacher_via_torch: complete cfg/class wiring on first dusk run "
                     "(ckpt state-dict keys recorded then); structure documented in the runbook")


def student_via_fd(lib_path: str, bank: str, off: str, ckpt: str, max_total: int = 600):
    """REAL (dusk): quantized student via flint_full_driver (m3_depth_gate lineage).
    Returns greedy_fn(prompts) -> list[np.ndarray[int]] continuations + top1 list.
    Full logits NOT exposed by the .so emit path -> F2 unavailable on this backend."""
    if not os.path.isdir(FLINT_DRV_DIR):
        raise SystemExit(f"flint driver dir not found at {FLINT_DRV_DIR}: fd backend is dusk-only")
    sys.path.insert(0, FLINT_DRV_DIR)
    import flint_full_driver as fd  # type: ignore[import-not-found]  # mirrors m3_depth_gate.py

    raise SystemExit("student_via_fd: complete emit-loop wiring on first dusk run (fd.open_bank/"
                     "create_session/emit per scripts/m3_depth_gate.py); interface documented here")


def fixture_load_models(teacher_ckpt: str, student_bank: str, student_ckpt: str, device: str):
    """CPU fixture backend: MiniTeacher + MiniStudent with the exact callable
    interface load_models() promises. teacher_topk_fn re-derives top-k from the
    fixture teacher logits; student exposes full logits (fixture-only luxury)."""
    teacher = MiniTeacher()
    student = MiniStudent(teacher)

    def teacher_topk_fn(prompts):
        outs = {"topk_ids": [], "topk_vals": [], "tokens": []}
        for p in prompts:
            seed_tok = int(np.frombuffer(p.encode(), dtype=np.uint8).sum() % teacher.vocab)
            toks = [seed_tok]
            lgs = []
            for _ in range(24):
                lg = teacher.logits(np.array(toks))[-1]
                lgs.append(lg)                      # distribution FOR the next generated token
                toks.append(int(lg.argmax()))
            lgs = np.stack(lgs[:-1]).astype(np.float32)   # per generated token, aligned 1:1
            k = min(TOPK, teacher.vocab)
            part = np.argpartition(lgs, -k, axis=-1)[:, -k:]
            vals = np.take_along_axis(lgs, part, axis=-1)
            order = np.argsort(-vals, axis=-1)
            outs["topk_ids"].append(np.take_along_axis(part, order, axis=-1).astype(np.int32))
            outs["topk_vals"].append(np.take_along_axis(vals, order, axis=-1).astype(np.float32))
            outs["tokens"].append(np.array(toks[1:], dtype=np.int32))
        return outs

    def student_fn(prompts):
        out = {"tokens": [], "logits": []}
        for p in prompts:
            seed_tok = int(np.frombuffer(p.encode(), dtype=np.uint8).sum() % student.vocab)
            toks = [seed_tok]
            lgs = []
            for _ in range(24):
                lg = student.logits(np.array(toks))[-1]
                lgs.append(lg)
                toks.append(int(lg.argmax()))
            out["tokens"].append(np.array(toks[1:-1], dtype=np.int32))
            out["logits"].append(np.stack(lgs[:-1]).astype(np.float32))
        return out

    return teacher_topk_fn, student_fn
