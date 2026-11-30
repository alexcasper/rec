# Blocker analysis — rec lane (2026-11-28, w17:pQ)

Per alex directive (push performance, megakernel rewrites authorized): blocker
understanding documented before rewriting. Primary target = rec-6ob fused-dequant
effective-bandwidth gap.

## Blocker 1 — fused-dequant effective-bandwidth gap (PRIMARY, rec-6ob)

**What is slow**: INT4-affine dequant-gemv effective DRAM bandwidth ~38 GB/s
aggregate vs llama.cpp-Vulkan ~64 GB/s; incumbent leads 2.33x at byte parity
(rec-xh7 decision matrix, d8f55cb). Per-shape A9 standalone microbench:
expert_gate [512,2048] 61.23 GB/s, q_proj [4096,2048] 34.04, o_proj [2048,4096]
34.25, lm_head [150144,2048] 76.67 — small-N shapes are the deficit.

**Evidence (this cycle's controlled mutations, all on c1-pinned mid int8kv,
within-leash ABBA)**:
- Load width 4B->8B (V4LOAD): NULL (-0.2% short). Not load-instruction-bound.
- uint4 dot32_raw lane mapping (GM1): -1.2% short. Mapping change hurts.
- LDS wave-pool staging (GM3): -6.6/-10.8%. Staging path hurts.
- Contiguous slab assignment (SLAB): -5.8% short. Round-robin interleave wins.
- Idle-warp L2 warm (PF): -1.1/-1.5%. Warm window too small to matter.
- Barrier cut (ACT_FOLD): null. Grid barrier not the bottleneck.
- Tail/unroll: provably inert (bit-identical emits, rec-2w2).
- 10 axes total measured, ZERO positive (ledger on rec-muy).

**Why (working mechanism)**: latency/occupancy-bound, not instruction-bound and
not naive-BW-bound. Occupancy arithmetic on gfx1150: VGPR 248/256 -> 1 wave/SIMD
-> 4 waves/CU regardless of LDS (24.4 KiB/wg allows 5 wg/CU on 128 KiB). At 4
waves/CU a small-N gemv (512 KiB per matrix) cannot keep enough row streams in
flight to approach DRAM peak; large-N lm_head (150 MiB) saturates better (76.7
GB/s). Consistent with every memory-shape mutation being null/negative: the
kernel is concurrency-starved, and reshaping streams at fixed occupancy cannot
fix that. llama.cpp's 64 GB/s on the same shapes implies ~2x our concurrency or
deep async prefetch.

**Diagnostic experiment armed**: worker-count scaling sweep (it13, w8base short
rows, workers 8/16/24/32, gated). If tok/s scales with resident workgroups ->
concurrency-starved (rewrite = more waves: cut VGPR below 128 for 2 waves/SIMD,
or restructure phases for more parallel streams). If flat -> hard BW ceiling
(rewrite = async-copy pipelines / different dequant dataflow).

**What unblocks**: the sweep result selects the rewrite axis; then compile-gated
VGPR-cut / async-pipeline candidates per standard protocol (default-off,
flag-off parity, det x2, ABBA within-leash). Rewrites explicitly authorized by
alex 11-28; correctness gates first (token-exact at byte parity or explicit
non-parity flag).

## Blocker 2 — rewrite obstacles (known hazards, rec-0v1/rec-21a lineage)

- VGPR-256 spill race: out-of-line tails pushed codegen to VGPR-max with a
  layout-luck-dependent nondeterminism (rec-0v1 root cause; pinned via c1).
  Any rewrite must re-check VGPR + fresh-session det before ABBA.
- LDS 33 KiB co-residency budget: persistent-workgroup co-residency breaks past
  ~33 KiB LDS (rec-6ob.1); +16 KiB pools are risky.
- Launch cap 0.25 s (wrap512/depth8192 emits at mid) — inline-tail style
  rewrites historically cost ~15% deep-prefill launch (NOTAILB 0.288 s).
- Unpushed pin commit 5084897-lineage on the lane branch: rewrites build on the
  pinned source; keep default-off flags so the record recipe is reachable.

## Blocker 3 — albion-gated items (rec-18h, rec-6ob deps)

rec-18h (fp8 KV, OCP e4m3/e5m2, RDNA4 gfx1201) and rec-6ob measurement deps are
gated on albion hardware, which is still DARK. gfx1150 (dusk) cannot measure
RDNA4 behavior; fp8 KV viability on gfx1201 stays unmeasured. Unblocks when
albion returns; no dusk-side action possible.

## Blocker 4 — full-config memory contention (rec-xh7 milestone 3)

22 GiB bank + 18.5 GB flint GGUF cannot co-reside on dusk's 46 GB. Serialized
gated windows with an ops_flint pause window required for megakernel-side rows.
Bank provenance confirmed (flint-int4 @3b93f905, checkpoint of record per alex
ruling 11-28 — rec-are step 0 RESOLVED, no MLX re-source). Unblocks via
ops_flint window coordination.

## Status ledger

rec-are step 0: CLOSED (affine flint-int4). rec-muy: REOPENED (rewrite
authorization). rec-6ob: REOPENED, PRIMARY (bandwidth diagnosis -> rewrite).
rec-18h: albion-gated. Incumbent run of record: c1-pinned mid recipe (short
~184.5-185.5, ctx8192 ~31.2-31.7 tok/s this cycle, det bba950cd06bd, cap clean).

## Status ledger update (11-28 08:xxZ, w17:pQ)
- it13 worker sweep COMPLETE (it13-20261128T001900Z, verified): w8 184.64 -> w16 193.47 tok/s short (+4.8%, 8/8 pairs, gates clean); w24 refused (24 > max co-resident 16), w32 gate-skipped. Concurrency starvation confirmed; saturation = 16 workers.
- it13 gate + R0 reconciliation: 16 workers = 2 blocks/CU x 8 CUs; VGPR 248/251 (wave32) = 4 waves/SIMD already satisfies 2 blocks/CU; LDS 24.4 KiB/workgroup also caps at 2 blocks/CU (4 blocks would need <=16 KiB, 4x24.4=97.6 > 64 KiB/CU). Occupancy is DOUBLY capped at 2 blocks/CU.
- it15 GEPA_VGCUT (launch_bounds(256,4) spill-force): VGPR UNCHANGED (248/251) - bound ignored as LDS-infeasible; side effect sgpr_spill_count 190 + scratch traffic = pure overhead. Verdict: VGPR-cut-below-128 is DEAD as a standalone lever; the occupancy ceiling only moves if BOTH LDS <=16 KiB AND VGPR <=128 land (structural rewrite: staging-pool redesign), else per-wave MLP (R1) is the only lever. det/ABBA rows for vg pending in it15-* (candidate expected null-or-negative; spill-only delta).
- it15 vg det/ABBA: retired before rows landed (gate-wait under harvest load); measured facts stand: VGPR unchanged 248/251 under launch_bounds(256,4), sgpr_spill 190 + 6 scratch ops (spill-only delta, bound LDS-infeasible). Candidate abandoned as pure overhead.
- it16 (in flight): R1 per-wave MLP candidate = r1f row-hoist (64-dword quarter stride, flag-off parity proven) det x2 + gated ABBA vs fresh w8f. Acceptance: det canonical bba950cd06bd + short-row win; non-parity -> rec-pp2 before acceptance.
- R1f det x2: BOTH md5 bba950cd06bd = canonical parity PASS (byte-parity proven; rec-pp2 not required for a parity-clean win). Caveat: det emit 2 timing pair under flint:busy,e4b:busy not comparable (197 vs 61.9 ms/pos). ABBA legs re-armed as it17 (pid 2769021, strict flint/e4b-idle pairing, 4h patience).
