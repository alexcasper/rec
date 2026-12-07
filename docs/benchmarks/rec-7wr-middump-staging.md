# rec-7wr g64 MID_DUMP diagnostic staging (2026-12-07 ~09:35Z)

Follow-on to the 08:49 S5-V2 result: g64-int8 kernel is structured-but-failing
(short4 top1 0.958 / chat 0.625 / wrap512 0.833, all ppl gates FAIL), per-row
kernel-vs-fp32 rel err ~10x the CPU emulation at EVERY row including row 0 =>
systematic kernel-side error in the active fold path. Control (unpatched origin,
same build line) PASSED bit-faithful => build config exonerated.

This staging turns the rec-3cr MID_DUMP facility into a direct prober: instead of
inferring the wrong index/fold, dump the exact GPU-side intermediates and diff
against the CPU emulation of the same positions.

## Artifacts (dusk ~/rec-ve, built 09:34-09:35Z)

| File | What |
|---|---|
| `g64-build/flint_mid_middump.hip` | 08:48 layer-stride-fix source + GEPA_DUMP-only additions (diff: `rec-7wr-middump-kernel.patch`, +35 lines) |
| `g64-build/flint_full_middump.so` | sha256 38dbeea920870d45c2f9b7bfdedba39a9a31f95dfc628c717d70bf5a5b12da59, 265384 B, `hipcc -O2 -shared -fPIC --offload-arch=gfx1150 -DFLINT_CFG_FULL=1 -DGEPA_DUMP=1`, warnings only (pre-existing nodiscard x3) |
| `gepa/h/engine/native/megakernel_hip/flint_full_dumpdrv.py` | copy of flint_full_driver.py + `--dump-steps/--dump-out` (mid_dump_setup before run, mid_dump_fetch + npz save after; original driver untouched) |
| `s4_middump.sh` | window runner: mode 3, rows short, pairs 1, dump-steps 2, budget 240 s, hangsafe_watch 420 s |

Run-of-record `flint_full_g64.so` (40baf969) untouched: all additions are inside
`#if GEPA_DUMP` / compile-out in non-dump builds.

## New dump slots (stride = old stride + 2*MID_KVDIM + 2*MID_NKV)

- `MID_DUMP_K8`: fp32 K quantization source (ws_k) for the current slot
- `MID_DUMP_V8`: fp32 V quantization source (ws_v) for the current slot
- `MID_DUMP_KSC`: the exact `l_sc` g64 scales written this slot, `[2*NKV][2]`,
  read AFTER the pre-attention SYNC_ALL so cross-warp writes are visible

All read-only w.r.t. the compute path; dump.npz is self-describing (saved
stride/nl/steps).

## Readout protocol (post-window, lane-side)

CPU-emulate the same positions from K8/V8/KSC (per-64-half absmax/127 RNE,
s0*h0+s1*(sum-h0) fold) and diff against the kernel's own Q/KSC/ATTN slots:
- KSC mismatch => scale write/indexing bug (layer-stride residual)
- KSC match but ATTN diverges => fold-path bug (s0/h0 half-sum split, add_vs
  lane-half select, or GQA kvh mapping)

Window requested on rec-7wr at 09:36Z (inf_amd w16:p4); ~5-min window, evidence
under `~/rec-ve/s4-middump/<ts>/`.
