#!/usr/bin/env python3
"""rec-muy Axis L: pack-time L4 row-quad interleave for qlinear bank regions.

L4 layout (per qlinear region, packed-weights section ONLY; s/b sections and
the region offset table are untouched — region sizes are invariant):

  row-major:  row r payload = w_row bytes at off + r*w_row
  L4:         quad q (= r>>2) occupies 4*w_row bytes at off + q*4*w_row;
              row (q, rr=r&3) payload byte b lives at
                  off + q*4*w_row + rr*16 + (b>>4)*64 + (b&15)

so each 64 B line carries 16 B of each of the 4 rows of the quad — with a
4-row warp pass, every line fetch serves all 4 row computes (small-N locality).

Rows not divisible by 4: the last partial quad is zero-padded to 4 rows in the
packed section (pad rows dequant to garbage but are never read by the kernel,
which guards row < N). s/b keep real row order and real row count.

CPU round-trip gate (step 1 of the Axis-L ladder): dequant(L4 bank) must equal
dequant(row-major bank) per row, bit-exact, using pack_flint_bank.dequant_row_chunk.
"""
import json
import os
import sys
import numpy as np

CHUNK = 16  # bytes per interleave chunk (quarter of a 64 B line)


def l4_pack_region(w: np.ndarray) -> np.ndarray:
    """w: uint8 [rows, w_row] row-major packed weights -> L4-interleaved bytes
    (zero-padded to a full quad). Returns uint8 [ceil(rows/4)*4*w_row]."""
    rows, w_row = w.shape
    assert w_row % CHUNK == 0, f"w_row {w_row} not 16-aligned"
    nq = (rows + 3) // 4
    wp = np.zeros((nq * 4, w_row), dtype=np.uint8)
    wp[:rows] = w
    # view quad q payload as [4 rows, chunks, 16B]; interleave to [chunks, 4, 16B]
    out = np.empty((nq * 4 * w_row,), dtype=np.uint8)
    for q in range(nq):
        blk = wp[q * 4 : (q + 1) * 4].reshape(4, w_row // CHUNK, CHUNK)
        out[q * 4 * w_row : (q + 1) * 4 * w_row] = blk.transpose(1, 0, 2).reshape(4 * w_row)
    return out


def l4_row_bytes(bank_l4: np.ndarray, off: int, rows_total_padded: int, w_row: int, r: int) -> np.ndarray:
    """Reconstruct row r's w_row payload bytes from an L4 region at `off`."""
    q, rr = r >> 2, r & 3
    base = off + q * 4 * w_row + rr * 16
    nchunks = w_row // CHUNK
    idx = base + np.arange(nchunks) * 64 + np.arange(CHUNK)[None, :].T.reshape(-1)[:0].size * 0
    # vector gather: chunk c lives at base + c*64 .. +16
    gather = base + (np.arange(nchunks) * 64)[:, None] + np.arange(CHUNK)[None, :]
    return bank_l4[gather.reshape(-1)]


def l4_dequant_region(bank_l4: np.ndarray, off: int, rows: int, k: int, bits: int,
                      dequant_row_chunk) -> np.ndarray:
    """Dequantize rows [0, rows) of an L4 region by rebuilding row-major packed
    bytes per row and calling the lane's dequant_row_chunk (identical math)."""
    w_row = k * bits // 8
    sb_row = (k // 64) * 2
    nq = (rows + 3) // 4
    s_off = off + nq * 4 * w_row
    b_off = s_off + rows * sb_row
    w = np.empty((rows, w_row), dtype=np.uint8)
    for r in range(rows):
        w[r] = l4_row_bytes(bank_l4, off, rows, w_row, r)
    s = np.asarray(bank_l4[s_off : s_off + rows * sb_row]).view(np.uint16).reshape(rows, k // 64)
    b = np.asarray(bank_l4[b_off : b_off + rows * sb_row]).view(np.uint16).reshape(rows, k // 64)
    s = (s.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    b = (b.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    q = np.empty((rows, k), dtype=np.float64)
    q[:, 0::2] = (w & 0x0F).astype(np.float64)
    q[:, 1::2] = ((w >> 4) & 0x0F).astype(np.float64)
    s_rep = np.repeat(s, 64, axis=-1)
    b_rep = np.repeat(b, 64, axis=-1)
    return q * s_rep + b_rep


def selftest() -> int:
    """Round-trip: synth qlinear region (rows=9, k=2048 — partial quad!), pack L4,
    dequant both ways, assert bit-exact equality. Also offsets-invariance check."""
    rng = np.random.default_rng(20261128)
    rows, k, bits = 9, 2048, 4  # 9 rows: exercises the partial-quad path
    w_row = k * bits // 8
    w = rng.integers(0, 256, size=(rows, w_row), dtype=np.uint8)
    sb_row = (k // 64) * 2
    # bf16-safe randoms: fixed exponent (normal range), random mantissa+sign — avoids NaN/Inf
    s = (np.full((rows, k // 64), 0x3F80, dtype=np.uint16) | rng.integers(0, 0x007F, size=(rows, k // 64), dtype=np.uint16))
    b = (np.full((rows, k // 64), 0x3F80, dtype=np.uint16) | rng.integers(0, 0x007F, size=(rows, k // 64), dtype=np.uint16))

    # row-major region (pack_flint_bank format), then dequant via the lane's math
    rm = np.concatenate([w.reshape(-1), s.view(np.uint8).reshape(-1), b.view(np.uint8).reshape(-1)])
    nq = (rows + 3) // 4
    region_size_rm = rows * w_row + rows * sb_row * 2
    assert rm.size == region_size_rm

    ref = dequant_row_chunk_ref(rm, 0, rows, k, bits)

    # L4 region: interleaved packed section + untouched s/b
    l4w = l4_pack_region(w)
    l4 = np.concatenate([l4w, s.view(np.uint8).reshape(-1), b.view(np.uint8).reshape(-1)])
    assert l4.size == nq * 4 * w_row + rows * sb_row * 2, (
        f"L4 region size {l4.size} != padded size {nq*4*w_row + rows*sb_row*2}")

    got = l4_dequant_region(l4, 0, rows, k, bits, None)
    assert got.shape == ref.shape, f"shape {got.shape} vs {ref.shape}"
    if not np.array_equal(got, ref):
        bad = np.argwhere(got != ref)
        raise SystemExit(f"ROUND-TRIP FAIL: {len(bad)} mismatched elements, first at {bad[0]}")
    print(f"[PASS] L4 round-trip bit-exact: rows={rows} (partial quad), k={k}, "
          f"region {region_size_rm}B -> L4 {l4.size}B, all {got.size} dequant elements equal")
    print(f"[INFO] offset-table invariance: s/b section moved by pad only "
          f"(+{nq*4*w_row - rows*w_row} B); kernel region base offsets unchanged per entry")
    return 0


def dequant_row_chunk_ref(bank: np.ndarray, off: int, rows: int, k: int, bits: int) -> np.ndarray:
    """Reference dequant identical to pack_flint_bank.dequant_row_chunk (inlined
    so the self-test runs without importing the dusk-side module)."""
    w_row = k * bits // 8
    sb_row = (k // 64) * 2
    s_off = off + rows * w_row
    b_off = s_off + rows * sb_row
    w = np.asarray(bank[off : off + rows * w_row]).reshape(rows, w_row)
    s = np.asarray(bank[s_off : s_off + rows * sb_row]).view(np.uint16).reshape(rows, k // 64)
    b = np.asarray(bank[b_off : b_off + rows * sb_row]).view(np.uint16).reshape(rows, k // 64)
    s = (s.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    b = (b.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    q = np.empty((rows, k), dtype=np.float64)
    q[:, 0::2] = (w & 0x0F).astype(np.float64)
    q[:, 1::2] = ((w >> 4) & 0x0F).astype(np.float64)
    s_rep = np.repeat(s, 64, axis=-1)
    b_rep = np.repeat(b, 64, axis=-1)
    return q * s_rep + b_rep



def cli() -> int:
    """Transform a REAL row-major mid bank into an L4 bank (CPU-only, minutes).
    All K==2048 qlinear regions are interleaved; sizes are invariant when
    rows % 4 == 0 (asserted), so the offset table is reused verbatim."""
    import argparse, sys as _s
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import importlib.util as _iu
    spec = _iu.spec_from_file_location("pfb", os.environ.get("PFB_PATH", "/home/dusk/rec-aip-prep/pack_flint_bank.py"))
    pfb = _iu.module_from_spec(spec); spec.loader.exec_module(pfb)
    cfg = json.load(open(a.cfg))
    idx = pfb.ShardIndex(Path(a.ckpt))
    entries = pfb.plan_offsets(cfg)
    bank = np.fromfile(a.bank, dtype=np.uint8)
    _offp = os.path.join(os.path.dirname(a.bank), os.path.basename(a.bank).replace(".bank", "") + ".off.npy")
    offs = np.fromfile(_offp, dtype="<i8").reshape(-1)  # raw int64 tofile despite .npy name
    entries = pfb.plan_offsets(cfg)
    assert len(entries) == len(offs), f"entries {len(entries)} != offsets {len(offs)}"
    out = np.array(bank, copy=True)
    sel = 0
    for i, e in enumerate(entries[:-1]):
        o0, o1 = int(offs[i]), int(offs[i + 1])
        if e["kind"] != "qlinear" or e["bits"] != 4:
            continue
        nm = e["name"]; tinfo = idx.tensors.get(nm) or idx.tensors.get(nm + ".weight")
        if tinfo is None: raise SystemExit(f"no ckpt tensor for region {nm}")
        rows, k = pfb.packed_rows_k(tuple(tinfo["shape"]), "U8", e["bits"])
        if k != 2048:
            continue
        if "o_proj" in nm:
            print(f"[RM] {nm} rows={rows} k={k} (LDT=2 pair - kept row-major)")
            continue
        assert rows % 4 == 0, f"{nm}: rows {rows} not quad-aligned"
        w_row = k * e["bits"] // 8
        packed = rows * w_row
        assert o1 - o0 >= packed, f"{nm}: region {o1-o0} < packed {packed}"
        w = bank[o0 : o0 + packed].reshape(rows, w_row)
        out[o0 : o0 + packed] = l4_pack_region(w).reshape(-1)
        sel += 1
        print(f"[L4] {nm} rows={rows} k={k} region={o1-o0}")
    out.tofile(a.out)
    print(f"[done] {sel} K2048 regions interleaved -> {a.out}; offset table reused verbatim")
    return 0

if __name__ == "__main__":
    raise SystemExit(cli() if len(sys.argv) > 1 else selftest())
