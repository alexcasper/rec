#!/usr/bin/env python3
"""Lane-exact CPU emulation of the GEPA_L4 addressing formula (flint_mid_megakernel.hip,
L4.2 patch) vs the pack_l4.py numpy layout. Localizes the det-parity failure (9726c0a5190c).

Kernel formula mirrored EXACTLY as written in the L4.2 patch:
    rr16 = (row & 3) * 16 * LD
    lq64 = (lane >> 1) * 64 + (lane & 1) * 8
    wq   = W + (row >> 2) * 4096 * LD
    quarter j reads 8 bytes at wq + rr16 + j*16*LD + lq64      (p_j[0], p_j[1])

Packer layout (l4_pack_region, ground truth): quad q payload = for chunk c (16B):
    [row 4q+0 chunk c][row 4q+1 chunk c][row 4q+2 chunk c][row 4q+3 chunk c]
i.e. row (4q+rr) byte b lives at quad_base + (b>>4)*64 + rr*16 + (b&15).
"""
import numpy as np

ROWS, W_ROW, LD = 8, 1024, 1  # one full oct, LD=1 instantiation

rng = np.random.default_rng(20261129)
# row-major ground-truth payloads (what dequant expects)
w = rng.integers(0, 256, size=(ROWS, W_ROW), dtype=np.uint8)

# --- packer layout (l4_pack_region) ---
nq = ROWS // 4
packed = np.zeros((nq * 4 * W_ROW,), dtype=np.uint8)
for q in range(nq):
    blk = w[q * 4 : (q + 1) * 4].reshape(4, W_ROW // 16, 16)
    packed[q * 4 * W_ROW : (q + 1) * 4 * W_ROW] = blk.transpose(1, 0, 2).reshape(4 * W_ROW)

# --- kernel formula emulation: what the kernel READS for each (row, quarter j) ---
# the kernel treats the 8 bytes it reads at p_j as the row's quarter-j payload
kernel_rows = np.zeros((ROWS, W_ROW), dtype=np.uint8)
mismatch = []
for row in range(ROWS):
    q, rr = row >> 2, row & 3
    base = q * 4096 * LD
    for j in range(4):
        for lane in range(32):
            rr16 = rr * 16 * LD
            lq64 = (lane >> 1) * 64 + (lane & 1) * 8
            off = base + rr16 + j * 16 * LD + lq64  # <-- formula as written in the patch
            # the 8 bytes the kernel consumes for (row, j, lane)
            b = packed[off : off + 8]
            # where the packer model says quarter j, lane's 8 bytes live
            want_off_row = 256 * j + lane * 8
            c, wi = want_off_row >> 4, want_off_row & 15
            want = packed[q * 4 * W_ROW + c * 64 + rr * 16 + wi :][:8]
            if not np.array_equal(b, want):
                mismatch.append((row, j, lane, int(off - base), int(c * 64 + rr * 16 + wi)))

print(f"mismatched (row, quarter, lane) reads: {len(mismatch)} of {ROWS * 4 * 32}")
if mismatch:
    rows_hit = sorted(set(m[0] for m in mismatch))
    quarters_hit = sorted(set(m[1] for m in mismatch))
    print(f"  rows affected: {rows_hit}")
    print(f"  quarters affected: {quarters_hit}  (quarter 0 = j*0 term, matches by construction)")
    r, j, l, got_off, want_off = mismatch[0]
    print(f"  first: row={r} quarter={j} lane={l}: kernel offset(in-quad)={got_off}, "
          f"packer-model offset={want_off}, ratio={got_off / want_off if want_off else 'n/a'}")
    # exact fix derivation: quarter j spans 16 chunks = 16*64 = 1024*LD bytes
    print(f"  fix: quarter term must be j*1024*LD (16 chunks x 64B line), not j*16*LD "
          f"({16 * 64} vs {16})")
    verdict = "MISMATCH LOCALIZED: kernel quarter-step j*16*LD is wrong; correct is j*1024*LD"
else:
    verdict = "MATCH: kernel formula == packer layout (suspect shifts to (b) non-gemv consumers)"
print("VERDICT:", verdict)
