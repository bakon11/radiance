# Decode 2× — the design from TensorFold's decode kernels (slice 115, host-only)

**Target:** 74.6 ms/step → ~40 ms/step (doc 39.2 → 72–82 tok/s at today's 2.91 tok/step; 100 tok/s
needs ~34 ms/step at 3.3 tok/step). **Read:** TF `~/ai/tools/TensorFold-src` on the Mac (Apache-2.0:
`zig/kernels/metal/deepseek_v41/tfq6_dec_{merged,1sg,split}.metal`, `tfq6_common.metal`,
`mv_mma.metal`, `csa2_sgmm.metal`, `fused.metal`, `glue_tmp.metal`, and the host encode in
`zig/src/families/deepseek_v41/metal/{layer,attn,moe_tfq6}.zig`), our 109/110 and
`docs/plans/decode-parity.md`. 112's wall table (`docs/reports/112-decode-stepbench.md`) was not
committed yet; if it lands, its table replaces §2.

## 1. How TF structures a decode step, vs ours

Per layer (hidden 5120 → the `fold` wide path; `layer.zig`):

- `f.mixSums` (2: `hcmix_part` + `hcmix_fin`) + `fold.prenormPost` (1: rmsnorm + act quant + the
  **previous** sublayer's hc post folded in). Same 2-launch hc mix as ours (`mhc_mix` 86/172).
- attention ~25: q/wkv/compressor `g.mv` ×4–5, `f.normq` 1 (q_norm+actq), `f.kv` 1 (kv_norm+RoPE+
  actq+scatter into both mirror slots), `cp.pool2` 1, `wq_b`/`ix_wq_b` 2, rmsnorm 1, rope 3,
  `ix_wk` 1, fp4pack 2 + pack 1, rmsnorm 1, `indexer.select`, decode attention 1–3, actq 1, wo_a 1
  (G groups in one dispatch) + wo_b 1. With the optional fast-decode pack loaded, `x3ProjWaveBatch`
  runs wq_a+wkv+comp in **one** dispatch.
- MoE **6–8**: `prep_x` 1 (tokens → the two FWHT-rotated forms), gate/up 1–2, `gu_reduce` 1
  (split-K reduce + FWHT-128 × `sv` + clamped SwiGLU × route weight + bf16 round + down prep),
  down 1–2, `down_reduce_combpost` 1 (reduce + 8-group top-k tree + shared-expert add + **hc post**).
- One encoder per forward, cut into a few command buffers (GPU runs one while the host encodes next).

TF is ~35 launches/layer — the same order as our 1,334/step (110: 43 layer passes, `gemm_nt_ggml`
562, `moe_gemm_ggml` 80, `attn_sparse_sink` 43, `mhc_mix` 86/172, `swiglu_clamped` 86, `moe_scatter`
+`moe_gather` 43 each, `mhc_post_collapse_rmsnorm` 78, `rmsnorm_rope_roundtrip` 50) — and 110 proved
launch count is not the wall (−266 launches, 0 tok/s). What TF has that we don't:

1. **Per-expert token grouping.** `slots[] = (expert, start, cnt)` per layer; grid.z is a *slot*
   (×2 for gate/up), not a routed row. `tfq6_dot_{m1,m2,multi}_t` decode the weight once and carry
   1/2/3/4 tokens in registers (`half4` FMA, `float4` acc). Variants `m1`, `m2`, `m23`, `multi` are
   dispatched together, each early-returning slots whose `cnt` doesn't match — no row padding.
2. **No serial reduction tail.** 32-lane simdgroup covers 16 output rows (2 lanes a row, each a half
   of the 128-col block); K is split **inside** the threadgroup across KS simdgroups (KS=8 → 256
   threads gate/up, 6 → 192 down) with `sh[KS][16]` partials. A 32-thread grid-split-K form
   (`*_1sg_gks_merged`, `gid.y=sk` into a part buffer) is the M=1 / spec-off band.
3. **fp16 group sums**: int8 codes → `half4`, `fma(w, x, hacc)` over the 128-value block, then one
   f32 `fma(bacc, scale*UNIT4, acc)` per block. That is TF's canonical arithmetic (its reference
   `dot_m1_t` uses the same `half4`).
4. **Fused glue that keeps the glue's bits** (`fused.metal`, `fold.metal`): hc post into the next
   prenorm, swiglu+actq, kv row, join+hc post in the down reduce.
5. **Tensor only where rows are dense**: `mv_mma` (16×16 matvec, `simdgroup_matrix<float,8,8>`, 128
   threads, 32 chain accumulators → "32 K%32 chains then a 5-step tree", bit-equal to `mv`, "bits
   independent of the launch"), `csa2_sgmm` (sparse attention decode on 8×8 simdgroup_matrix, split-K
   parts + merge), `tfq6_pf_nax` prefill. **Zero tensor ops in decode MoE**: no `matmul2d` in
   `tfq6_dec_*.metal`.

## 2. The budget we are halving (doc verify step 74.6 ms/step, 2.91 tok/step; 95/96 profile)

| family | ms | calls | share |
|---|---:|---:|---:|
| `moe_gemm_ggml` (iq2/iq3 gate_up+down) | 19.9 | 80 | 27 % |
| `gemm_nt_ggml` (dense verify, `gg_warr`/`gg_mvb`) | 7.9–9.2 | 562 | 12 % |
| `attn_sparse_sink` (mh4, thread FMA) | 5.6–7.0 | 43 | 9 % |
| `logits_gemm_ggml` + `moe_gemm_q` + `row_topk` | 5.2 | 9 | 7 % |
| `embed_lookup_planes` (host) | 1.9–6.8 | 2 | 3–9 % |
| `mhc_mix` | 2.6 | 86 | 4 % |
| ~1,000 remaining tiny calls (swiglu 86, rmsnorm 61, post-collapse 78, scatter/gather 43+43, …) | ~12–13 | ~1,000 | 17 % |
| outside every op row (sync / advance / encode / waits) | ~20–30 | — | 27–40 % |

Caveat: the op rows are `GPUEndTime` spans and the sums disagree (positive 53–55, signed 41.7); 110
falsified the additive 8.2 µs/launch floor, so the old "13 ms launch" bucket is soft — 112 pins §2.
The family *order* is consistent across 91c/95/96: MoE, dense, attention, logits/draft ≥ 55 %.

## 3. Why 109's tensor GEMV missed the sparse band — and what TF does instead

109 shipped one threadgroup per expert routed-row block (**BM=8**) × 128 columns, `matmul2d(8,128,32)`
strict f32, weights decoded into a threadgroup tile (row stride 33). `matmul2d` needs M%8==0, so at
DS41 verify (T=36, ne=384, ~21 active experts, **1.7 rows/expert**) the 8-row tile is 79 % padding:
0.51–0.56× and the staging-only variant (0.45 ms vs base 0.38) proves tile padding + smem staging,
not the MMA, is the limit. The scalar `gg_moe_bf16` it falls back to has the opposite waste: one
thread per (routed row, output col) runs `gg_dot`'s serial 5120-MAC chain, so each expert's weight
row is re-decoded once per token that routes to it (÷1.7 traffic available at T=36).

TF's answer is **no MMA at all in decode MoE**: 1 row is the natural tile. `slots[]` collapses the
36 routed rows to 21 expert slots (≈15 with cnt=2, 6 with cnt=1); the kernel grid is over slots,
16 output rows per 32-lane simdgroup, 2 lanes per row, K across 8 simdgroups; the lean `cnt==1`
path has zero multi-token registers and the `cnt==2` path does two tokens per weight decode. That
is the band 109 says needs "a smaller-M tensor primitive or a non-staging matvec": TF chose the
non-staging matvec, in fp16, with per-expert grouping. Steal that, not a smaller tile.

## 4. The changes, in order (74.6 → ~40 ms/step)

| # | change | what | ms saved | effort | risk | exact? |
|---|---|---|---:|---|---|---|
| 1 | **MoE decode on TF's slot kernel + its two fusions** | `slots[]` from the scatter's `off[]/sorted[]`; new kernels in `r4d_ds41_ggml_dec.metal`: grid (N/16, 2·slots), 16 rows/1-sg, 2 lanes/row, KS=8/6 in-TG split-K, `m1`/`m2`/`m23`/`multi` cnt templates, fp16 group sums; then `gu_reduce` (split-K reduce + SwiGLU × route + bf16 + down prep) and `down_reduce_combpost` (reduce + top-k tree + shared add + hc post) replacing `swiglu_clamped` 86, `moe_scatter`/`moe_gather` 43+43, `mhc_post_collapse_rmsnorm` 78 and the `[pairs·2304]` eout round trip. | **−16** (moe_gemm 19.9→~8; glue −2.5) | M | high: order changes → **re-baseline** | re-baseline (bit-exact variant: keep per-unit sums + serial add, weight once/expert → **−6**, no drift) |
| 2 | **Dense/logits on the 32-chain + 5-step-tree order** | Replace `gg_warr_m*`'s serial tail (lanes 0..M-1 add 4×32 dependent sums per 32-unit chunk → 640 dependent adds per output row at K=5120, 6 of 32 lanes busy) with TF's `mv` order: 32 independent accumulators per row (lane l = the k≡l mod 32 chain), 5-step `simd_shuffle_xor` tree, same bits for every row count; add `mv_mma`-shape `simdgroup_matrix` kernel for M≥16 (logits/`moe_gemm_q`/prefill rows). | **−6.5** (`gemm_nt_ggml` 8.6→4.3, logits 2.9→1.4, moe_gemm_q 2.0→1.0) | M | high: every dense output moves a few ulp → **re-baseline** | re-baseline (one new canonical order; then MMA is bit-equal to it) |
| 3 | **Decode attention on simdgroup MMA** | TF's two shapes: `csa2_attn_dec` — 1 simdgroup per head, SWA-only, no threadgroup memory or barrier; `csa2_sgmm` — 4-sg 128-thread, `simdgroup_matrix<float,8,8>` QK^T and PV over window+512 selected, split-K parts + one merge. Ours is `attn_sparse_sink` mh4 thread FMA at M≤6 (`ds_nax` gated M≥64). | **−4** (6.5→~2.5) | M–L | med | re-baseline |
| 4 | **Glue folds + projection waves** | TF `fused.metal`/`fold.metal` folds (hc post into the next prenorm == `fold.prenormPost`; `f.normq`; `f.kv`; join+hc post already in #1) and `x3ProjWaveBatch`: same-shape independent projections in ONE dispatch (wq_a+wkv+comp; wo_a's G groups — we already do `gg_g8` for 8). Targets the ~12–13 ms tiny-call bucket and the per-pass syncs. | **−6 to −8** (tiny 12–13→7, ~1–3 sync) | M | low–med | **bit-exact** (TF's contract for `fused.metal`, and 110's 3 folds were exact) |
| | | | **≈ −33 → ~41 ms/step** | | | |

Derivations: #1 — traffic alone ÷1.7 (19.9 → 11.7, one weight decode per expert), then 2-lanes-per-row
+ 8-way in-TG K split + fp16 group sums; the exact variant (serial per-unit add kept) is **19.9 → ~14**.
#2 — `gg_warr_row` spends 5 chunks × 128 dependent adds in ≤M of 32 lanes; 32-chain ILP + 5-step tree
is 1.5–2× and is the one order `mv_mma` reproduces bit-for-bit.

## 5. Ranked slice drafts

1. **`116-moe-decode-slots`** — M — the TF MoE GEMV: slots table, 16-row/1-sg, KS=8/6 in-TG split-K,
   cnt templates, fp16 group sums; row bench first at the real T=36/ne=384 counts (109's harness),
   then the gate swap in `gg_moe_m`. **−6 exact / −12 re-baseline.**
2. **`117-moe-decode-fuse`** — M — `gu_reduce` + `down_reduce_combpost` (split-K reduce + SwiGLU +
   route + bf16 + down prep; reduce + top-k tree + shared add + hc post). Kills 86 swiglu + 43+43
   scatter/gather + 78 post-collapse + the eout round trip. **−3 to −5, re-baseline.**
3. **`118-dense-decode-chains`** — M — the 32-chain/5-step-tree order for `gg_warr`/`gg_mv` + an
   `mv_mma`-shape kernel at M≥16; covers `gemm_nt_ggml` 562, `logits_gemm_ggml` 2, `moe_gemm_q` 6.
   **−6.5, re-baseline.**
4. **`119-attn-decode-sgmm`** — M–L — `csa2_attn_dec` (1-sg/head, no smem) + `csa2_sgmm` (4-sg,
   8×8, parts + merge) for the decode band; new rec fixture (rec91c_attn* replay only M≥64).
   **−4, re-baseline.**
5. **`120-decode-glue-waves`** — S–M — hcpost-in-prenorm, normq, kv-row folds + same-shape
   projection wave batching; **bit-exact**, no battery re-pin. **−6 to −8.**
6. (parked) **`121-spec-acceptance`** — adaptive depth is refused on Metal (no `dflash_couple_propose`
   device row, 108); 3.3 tok/step is the cap that turns 40 ms/step into 82 tok/s.

116 and 118 are independent and carry ~⅔ of the cut; 117 rides on 116's partial buffer.
Credit: the structures are TF's (Apache-2.0), the numbers are ours (96/109/110).
