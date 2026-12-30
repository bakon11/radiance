# 123 — Mistral on Metal rows #3: `mqa_attn_sparse` h256 fp8_ds + `ple_conv` / `gdp_chunk` / `relu2_clamped`

**Branch** `night/123-mistral-metal-rows3` (fork) · base `night/122-mistral-metal-rows2` `613789a4` · tip `6647b8de` · 2026-12-29
**Verdict:** the four Mistral/NemoChonk prefill hotspots that still ran libref on the Mac are Metal
device rows: `mqa_attn_sparse` head_dim 256 kv_dtype `fp8_ds` (51.6 % of 122 prefill) plus its
bf16 twin, `ple_conv` (11.4 %), `gdp_chunk` (10.9 %) and `relu2_clamped` (7.0 %). All pass
`rad-kbench` against libref (fp8_ds included); `relu2_clamped` is bit-exact. Net Mac `:8020`:
prefill 12.84 → **108.31 tok/s** @769 and 6.91 → **126.84** @2046 (8.4× / 18.4×); decode (16 tok)
3.35 → **8.22 tok/s** @769 and 2.76 → **9.24** @2046 (2.45× / 3.35×).

## Files changed

| file | +/- | what |
|---|---|---|
| `libr4d/r4d_ds41_attn.metal` | +351 | `ds_mqa_sparse_h256_bf16` / `_fp8ds` (warp a (row, head), lane 8 dims, e4 table for fp8_ds, f32 online softmax, p rounded bf16 before PV, optional i8/scale FWHT128 epilogue); `ds_ple_conv_bf16`, `ds_gdp_chunk_bf16`, `ds_relu2_clamped_bf16` |
| `libr4d/r4d_ds41_attn_metal.mm` | +293 | pipelines `ds_mqa_sparse_h256_{bf16,fp8ds}`, `ds_ple_conv_bf16`, `ds_gdp_chunk_bf16`, `ds_relu2_clamped_bf16`; structs `DsMqaA`/`DsConvA`/`DsGdpA`/`DsReluA`; launchers `mqa_m75`/`conv_m75`/`gdp_m75`/`relu2_m75` + externs |
| `libr4d/r4d_ds41_ggml_metal_rows.cpp` | +55 | constraints copied from HIP/gen_rows (`cMetalMqaSparseBf16/Fp8ds`, `cMetalPleConv`, `cMetalGdpChunk`, `cMetalRelu2Clamped`); five `ROW_DEV_NOTUNE` rows; prototypes |
| `libr4d/r4d_shapes.cpp` | +27 | `r4d_shape_mqa_attn_sparse` — libref's shape fn refuses `fp8_ds`; this hook describes the 528-byte U8 row (and bf16 by the libref rule) so kbench can test the fp8_ds row |

## 1. `mqa_attn_sparse` h256 fp8_ds (+ bf16) — kbench pass

- **Declare conditions copied exactly** from `libr4d/r4d_rows.cpp:3342–3351` (`cMqaSparseBf16` /
  `cMqaSparseFp8ds`): M 1..65535, heads 1..64, head_dim=256, block_size≥1, dtype bf16,
  kv_dtype bf16 or fp8_ds.
- **Kernel** (`ds_mqa_h256_body<FP8>`): one 32-lane warp a (row, head); lane L owns dims 8L..8L+7
  (8 consecutive). fp8_ds row layout [K e4m3 256 | V e4m3 256 | 4 f32 scales]: K scale at bytes
  512+4·g, V scale at 520+4·g (g = dimchunk/128); dequant exact `e4[code] * scale`; bf16 twin reads
  the 512-byte bf16 row. f32 online softmax with running max-subtraction and rescale; `p` rounded
  to bf16 before PV, denominator the f32 sum; out rounded bf16; empty row zero; slots <0 or
  ≥max_slots skipped.
- **Optional epilogue** (o_q i8 + o_scale f32, qgroup 128/256): 128-wide unnormalised FWHT (local
  butterflies then 4 `simd_shuffle_xor` lane stages), amax reduced over lane groups (8 for qgroup
  128, 16 for 256), scale = amax/127 (1 when amax 0), saturating bf16-style round/rint clamp to
  ±127; lane 0 of each group writes the scale. Only 5-op path tested by kbench (oq/os absent).
- **Launcher** validates q/out head matrices (rank 2 packed or rank 3 strided), kv shape
  [pages≥1, 1, block_size, ≥row], slots/len, oq/os; `mqa_m75` parses kv_dtype and dispatches
  `P_MQA_FP8` or `P_MQA_BF`; grid (M, heads), 32 threads a threadgroup; Q row pitches honoured.
- **kbench** (`rad-kbench -m mistral .rad --op mqa_attn_sparse --max-cases 1`): bf16 run
  **10 checked, 10 passed, worst rel_l2 = 1.724e-03** (tol 2e-2 for `attn_*` bf16); fp8 run with
  `--kv-cache-dtype fp8` **20 checked, 20 passed, worst rel_l2 = 1.724e-03**, 2 of 499 rows ran
  (both Metal mqa rows; shape hook supplies the fp8_ds operand descriptors).

## 2. `ple_conv`, `gdp_chunk`, `relu2_clamped` — kbench pass

| row | declare | kbench (Mistral .rad, `--max-cases 1`) | worst rel_l2 |
|---|---|---|---|
| `relu2_clamped_bf16_metal` | M≥1, n≥1, dtype bf16 (exact `cRelu2Clamped`) | 30 checked, **30 passed, 0 failed**, bit-exact | **0.000e+00** |
| `ple_conv_bf16_metal` | dtype bf16, width 1..5, dilation 1..4 (exact `cPleConv`) | 10 checked, **10 passed, 0 failed** | 1.327e-06 |
| `gdp_chunk_k128_bf16_metal` | head_k=128, head_v 32..128 step32, householder 2..4, heads 1..65535, bf16 (exact `cGdpChunk`) | 10 checked, **10 passed, 0 failed** | 8.650e-05 |

- **ple_conv**: one thread a (seq, channel); dilated causal window ≤16 floats in registers;
  `cu` varlen; optional cidx slot (else seq), has_init (warm vs zero), num_accepted (slice
  `nacc-1 .. nacc-1+M`); conv state `[slots, n, depth]` read/written with strides; silu in f32;
  optional residual add; state keep/append writes mirror libref (warm chunk re-slices window,
  nacc path shifts state and appends x). Weight tap layout honoured. `hist=(width-1)*dilation`.
- **gdp_chunk**: one threadgroup a (seq, head), `head_v*8` threads; 8 lanes a head_v row each
  holding 16 state columns in registers; per token: decay from A_log/dt_bias with softplus and
  lower_bound, scale state; for j&lt;householder: shared 128-float k normalization with 8-lane
  `simd_shuffle_xor` norm/dot reduction, beta sigmoid gate, update `S += u*k_n`; then q norm with
  scale and output store bf16. State read/write at requested slot with strides (ss0/ss1, row 128
  dense); slot<0/out-of-range zeroes out and skips state; has_init optional. Both prefill
  varlen and kbench `gdp_shape` shapes pass.
- **relu2_clamped**: flat grid-stride kernel, one thread an element with own row pitches;
  `vp = max(v,0)` (NaN preserved), `t = limit*1` for `vp > 20*limit` else `limit*tanh(vp/limit)`,
  optional `round` bf16 round-trip, non-negative clamp, `t*t` rounded bf16. Matched libref
  bit-for-bit on all 30 model cases (`round=0` and `round=1`).

## 3. Mac `:8020` measurement vs 122 (same 769 / 2046-token prompts, unprofiled)

| prompt | metric | 122 | 123 | ratio |
|---|---|---|---|---|
| 769 tok | prefill | 59.88 s / 12.84 tok/s | **7.10 s / 108.31 tok/s** | 8.4× |
| 769 tok | decode 16 tok | 4.48 s / 3.35 tok/s (draft 22/10) | **1.83 s / 8.22 tok/s (draft 19/10)** | 2.45× |
| 2046 tok | prefill | 296.11 s / 6.91 tok/s | **16.13 s / 126.84 tok/s** | 18.4× |
| 2046 tok | decode 16 tok | 5.44 s / 2.76 tok/s (draft 15/11) | **1.62 s / 9.24 tok/s (draft 17/9)** | 3.35× |

Profile of the 769 prompt (`--profile-ops`; profiled run not comparable on absolute wall): all
four rows run 100 % on `dev` sites (zero host calls): `mqa_attn_sparse` 136 calls / 60.9 ms total
(fp8_ds prefill ~0.53–0.65 ms/call at 769 tok; bf16 verify ~0.24 ms/call) vs 122's 34.20 s host;
`gdp_chunk` 64 calls / 209.8 ms (was 7.19 s); `ple_conv` 64 calls / 29.7 ms (was 7.57 s);
`relu2_clamped` 800 calls all `dev` (was 4.67 s). Remaining profiled cost sits in other ops
(e.g. `wres_write`, `rmsnorm_quant_fp8`, host `gdp_update` on decode verify, `gemm_nt_q`,
`moe_gemm_q`).

## 4. Quality sanity + state

- Greedy chat sanity on `:8020`: **4/4 correct** — Paris → `Paris`; RGB → `Red, Green, and Blue.`;
  17×23 → `391`; steel-vs-feathers → `Neither—they both weigh one kilogram.` No gibberish/refusal.
- Build note: MSL requires all thread attributes scalar or all vector same width; the `uint2`
  threadgroup-position kernels use `thread_index_in_threadgroup` (not
  `thread_position_in_threadgroup`) to satisfy the compiler.
- Harbor gate before edits: `radiance-1214-hip` **PASS** digest `7275699a89dd333c`
  (configure exit 0, build gfx1201 exit 0, 817.6 s). Edits are Metal-only except the shape hook
  in shared `r4d_shapes.cpp` (harmless extra symbol on HIP).
- Artifacts: `~/m120/123_kb_relu2.log`, `123_kb_ple_conv.log`, `123_kb_gdp_chunk.log`,
  `123_kb_mqa_bf.log`, `123_kb_mqa_fp8.log`, `123_probe_results.json`, `123_serve.log`,
  `123_serve_prof.log`. Mac daily restored `:8000` HTTP 200 (`DeepSeek-V4.1-Flash`, 164.80 GiB,
  14.3 s load); `:8020` stopped (000); AMD `:8010` stayed UP 200 throughout.
- Not landed: `gdp_update` Metal row (still host on Mac), `logits_gemm i8` exactness unchanged.
