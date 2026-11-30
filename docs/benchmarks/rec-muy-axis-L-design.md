# rec-muy axis L — quantize-time row-quad interleave (design sketch, 11-28, w17:pQ)

Status: DESIGN (no GPU work; it17d owns the window). Untracked draft per standing policy.

## Mechanism

Small-N shapes (q_proj [4096,2048], o_proj [2048,2048→4096], expert_gate [512,2048]) run
1–8 active rows per pass at 16 workers. Current layout: each row's 1024 B weight payload is
contiguous; N active warps stream N separate 1024 B streams → poor locality per 64 B line,
measured ~34 GB/s vs lm_head's 76.7 GB/s (long-N, one hot row set per warp).

Axis L interleaves at PACK time so that consecutive memory serves all rows of a quad:

    Layout L4 (per quad of 4 consecutive rows r0..r3, K=2048 → 1024 B/row):
      quad_base + j*64 + r*16  = row r's 16-byte chunk j   (j = 0..63, r = 0..3)
    Quad footprint: 4 KiB (was 4 × 1 KiB separate streams).

A 64 B line now carries 16 B of each of the 4 rows: with 4 rows in flight per warp-pass
(the quad unit), every line fetch serves all 4 row computes — one contiguous stream per quad
instead of four scattered streams.

## Kernel addressing change (K2048 gemv, non-WA8 path)

- Row base: `wr_r = Wq + quad*4096 + r*16` (Wq = quad-interleaved weight base).
- Quarter dwords: quarter q (512 B of row payload) = chunks 32q..32q+31 → dword index
  within the quad for row r, chunk c: `quad_i + r*4 + c` (dword units, 4 dwords/16 B chunk).
  The GEPA_R1 row-hoist's 8 loads (4 quarters × 2 dwords) become 8 loads at stride
  (64 dwords quad-line stride, 4 dwords row offset) — same hoist structure, new offsets.
- s/b (scales/biases, 32/group bf16) UNCHANGED — per-row side tables keep the current layout;
  only weight bytes move.
- Per-row dequant + FMA order unchanged → det canonical bba950cd06bd expected; explicit
  non-parity flag NOT anticipated.

## Packer change

pack_flint_bank (mid-8L): emit L4-interleaved quad blocks instead of row-major. Mid bank
967 MB → rebuild ~minutes, CPU-only. Bank format version bump; old banks rejected loudly.

## Gates (standard ladder)

1. Packer round-trip: dequant(L4 bank) == dequant(old bank) per row, bit-exact (CPU check).
2. Flag-off parity: kernel addressing change is under the same default-off define as the
   packer switch (GEPA_L4) — flag-off build must stay det-canonical.
3. det ×2 vs bba950cd06bd with the L4 bank (offset-double-bug lesson: index math asserted
   against the packer's own layout table in a CPU unit test first).
4. ABBA r1f+L4 vs w8f (or vs r1f if R1a wins first — L composes) short+ctx8192, quiet gate.

## Risk register

- Tail quads (N % 4 != 0): partial quads keep per-row guards; pad rows dequant to zero-weight
  (packer emits zero bytes) so no special-case in the kernel.
- Segmented path (segs[i].w): per-segment quad bases — same arithmetic with segment-local
  quad index.
- lm_head [150144,2048] already at 76.7 GB/s: apply L4 only to the small-N shape classes
  first (flag-selected instantiations), keep lm_head row-major to avoid regressing the
  healthy path.
