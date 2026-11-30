#!/usr/bin/env python3
"""Top-1 agreement extension for rec-muy L4.2 (rec-6ob charter gate): strict
kernel-vs-R0 (torch fp32 CPU reference) top-1 agreement on the eval_set_full_v1
ppl items. Artifact re-scoring only — reuses the same machinery as
score_w4a8.py (run() torch refs + kernel npz top1 ids).

Usage: PYTHONPATH=src:validation/megakernel_mid REC_REF_MMAP=1 python score_top1_ext.py CKPT EVAL KERNEL_NPZ OUT
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mid_mk_check as mk
import rec_mlx.torch_rocm as tr
import importlib.util as _iu

_spec = _iu.spec_from_file_location("score_w4a8", Path(__file__).resolve().parent / "score_w4a8.py")

ckpt, evp, knpz, out = map(Path, sys.argv[1:5])
ev = json.loads(evp.read_text())
ref = mk.Reference(ckpt, "cpu", "fp32")
model = ref.model
model.kv_store_dtype = None

# reuse the FProxy quant scope from score_w4a8 without re-executing its main flow
_src = Path(__file__).resolve().parent / "score_w4a8.py"
_code = _src.read_text().split("ckpt, evp, knpz, out = map(Path, sys.argv[1:5])")[0]
exec(compile(_code, "score_w4a8_head", "exec"), globals())

def run():
    with torch.inference_mode():
        return [model.forward(torch.tensor([it["tokens"]]))[0].float().numpy() for it in ev["ppl_items"]]

t0 = time.time()
base = run()  # R0: torch fp32-activations reference logits, per item [T, V]
print(f"{time.strftime('%H:%M:%S')} R0 logits done ({time.time() - t0:.0f}s)")

z = np.load(knpz)
kt = np.concatenate([np.asarray(x).reshape(-1) for x in z["top1"]]) if z["top1"].dtype == object or z["top1"].ndim > 1 else np.asarray(z["top1"]).reshape(-1)

agree, flips, n = [], [], 0
first_flip = None
for it, lg_r0 in zip(ev["ppl_items"], base):
    ids = np.asarray(it["tokens"][1:])
    am_r0 = lg_r0[:-1].argmax(-1)
    m = min(len(kt) - n, len(am_r0))
    k_ids = kt[n : n + m]
    d = np.nonzero(k_ids != am_r0[:m])[0]
    if len(d) and first_flip is None:
        first_flip = int(n + d[0])
    agree.append(float((k_ids == am_r0[:m]).mean()))
    flips.append(int(d[0]) if len(d) else None)
    n += m

res = {"kind": "top1_ext_kernel_vs_R0", "n_positions": n, "n_items": len(base),
       "top1_agreement": float(np.mean(agree)), "gate_97pct": bool(np.mean(agree) >= 0.97),
       "items_with_any_mismatch": sum(1 for a in agree if a < 1.0),
       "first_global_flip_pos": first_flip}
Path(out).write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
