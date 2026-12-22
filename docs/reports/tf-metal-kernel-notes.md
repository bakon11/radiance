# TF Metal kernel notes (for Radiance slice 93 / prefill)

Source read-only: `hlabs@192.168.1.165:~/ai/tools/TensorFold-src/zig/kernels/metal/deepseek_v41/`
(tensors/fold 1.4.5, DeepSeek-V4.1-Flash-1214). Host: macOS 27.3, Apple M5 Ultra (80 cores),
**Metal 4** → `#if __METAL_VERSION__ >= 400` MPP tensor ops are available to us too.
Borrow ideas, not code; credit TensorFold in any Result.

## What TF actually runs

- `tfq6_pf_nax.metal` (458 L) — MoE prefill on Metal 4 NAX: int8×int8→int32 `matmul2d(32,128,128)`,
  MT=64 rows per tile (`tfq6_dsv41_pf_tiles` builds a per-(expert, row-range) tile list from
  `slots`/`nslots`, chunks of 64 rows). Two compute kernels, 256 threads
  (`execution_simdgroups<8>`):
  - `tfq6_dsv41_pf_gu_nax` — *"Fused Gate + Up + SwiGLU + Down-prep"*: decodes TFQ6 weight
    blocks into a 128×128 int8 threadgroup tile (`sm.b`), quantizes bf16 activations per
    128-column block to int8 + a float per-row scale (`tfq6_pf_quant128_i8_su`), runs two
    matmul2d (A0/A1 = 32-row halves of the 64-row M tile), folds per-column `su` vectors,
    block scales (`scales[g_sc_off + rb*n_bc]`, one half per 128×128 block) and routing weights
    into the accumulators, then SwiGLU and writes the quantized down-prep input.
  - `tfq6_dsv41_pf_down_nax` — same shape for the down projection.
- `csa2_attn_nax.metal` (251 L) — Metal 4 NAX prompt attention, 16 heads × 512 dims per
  threadgroup, window 128, selected 512 (the sparse-attention path).
- `experts_mma.metal` (255 L) — the Metal 3.2 fallback: `simdgroup_matrix` expert tiles,
  ~16-row M tiles per expert, E4M3 activation quant.
- `mv_mma.metal` — *matvec* on simdgroup MMA, claims bit-equality with the scalar matvec.
- `tfq6_dec_merged.metal` / `tfq6_dec_1sg.metal` / `tfq6_dec_split.metal` — decode GEMV:
  merged split-K (in-threadgroup), plus an ultra-lean `cnt==1` Gate/Up path; per-expert-count
  specialisation instead of our one uniform verify kernel.
- `fused.metal` — *"split or fuse the phase-1 glue launches, each keeping the glue's bits
  exactly"*; `glue_tmp.metal` holds 13 small glue kernels (norm / gather / join / RoPE /
  act-quant …). TF's answer to our ~1593 launches / ~30 ms dispatch gap.

## Why this matters for Radiance

- **Pre-93 baseline:** our `libr4d/r4d_ds41_ggml.metal` had **zero** `simdgroup_matrix` / `matmul2d` hits: every GEMM/GEMV was thread-level FMA. Slice 93 added Metal 4 `matmul2d` 64x128x32 prefill kernels for dense `gemm_nt_ggml` (half decode, dense hi+lo compensation) and MoE `moe_gemm_ggml` (expert grid); every row below M=64 (including the decode band) stays thread-level FMA. TF's prefill is built on the M5 tensor path end to end.
- The TF recipe is: (1) decode weights on the fly into an int8 threadgroup tile, (2) quantize
  activations to int8 per **128-column** block with a per-row float scale, (3) `matmul2d`
  int8×int8→int32 with 8 simdgroups, (4) apply per-block weight scale + `su` vectors + routing
  weight after the int32 sum.
- The scale-granularity trap: the int32 MMA sum only allows **one** float scale per 128-wide
  K block. Radiance's q8_0 is per-32-block, q5_K/q6_K are per-256 superblocks with 16-wide
  sub-block scales → cannot be scaled post-accumulation without re-quantising to a per-128
  scale (lossy) or choosing a wider MMA dtype.
- Two candidate paths, both worth a quick prototype before committing:
  - **A. bf16×bf16→fp32 `matmul2d`** (Metal 4 supports it) — decode weight block to bf16 in
    threadgroup memory, no scale-granularity issue, costs 2 B per weight in smem;
  - **B. int8×int8→int32 NAX** with weights re-quantised per 128-block into the threadgroup
    tile (exactness must be proven bit-for-bit against the current gated battery).
- `matmul2d_descriptor(32,128,128)` with `execution_simdgroups<8>`, 256 threads, threadgroup
  A 64×128 int8 (+ 2× 32-row views) and B 128×128 int8 union'd with an int32 32×128
  accumulator is the TF tile shape — a starting point to copy numerically.

## Open questions the slice needs to answer with measurements

1. Does the M5 Ultra/Metal 4 build accept `MetalPerformancePrimitives` from our
   `r4d_ds41_ggml.metal` translation unit (version flags, deployment target)?
2. Which MoE width is the gate: `moe_gemm_ggml` per-call rows M is small for decode verify
   (M 1..6) and 64-row tiles help only for chunked prefill — measure M distribution first.
3. Exactness: TF publishes bit-equality claims; our battery requires the same. Decide per
   path whether int8 re-quant is bit-identical (probably not) — if not, how many rows change
   and whether the gate accepts it (91c/91d teach: do not claim without numbers).
4. Fallback: if Metal 4 NAX cannot be used in Radiance's build yet, `experts_mma.metal`
   (simdgroup_matrix, Metal 3.2) is the same idea at lower effort.
