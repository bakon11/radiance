# 109 — decode GEMV on the tensor path (slice B)

**Result:** landed `libr4d/r4d_ds41_ggml_dec.metal` (own MTLLibrary, 97 precedent;
`r4d_ds41_ggml.metal` byte-identical) with `gg_dec_moe_iq2_bf16` / `gg_dec_moe_iq3_bf16`: one
threadgroup per expert routed-row block (BM=8) x 128 output columns, the expert's iq2/iq3 weight
decoded once per block and shared by its routed rows, Metal 4 `matmul2d` 8x128x32 **strict f32**
(row stride 33) feeding bf16 outputs. **Bit-exact with `gg_moe_bf16` (bitdiff 0 on every bench
shape, 27k–614k outputs).** The row bench is the story: at DS41's sparse verify routing
(T=36, ne=384, ~21 active experts = 1.7 rows/expert) the mandatory 8-row MMA tile is mostly
padding and the tensor path is **0.51–0.56x** (slower), so it is **not** used there; on dense
routing (T >= 4*n_expert, avg >=4 rows/expert) it is **1.32–1.33x faster** and bit-exact.
Dispatch gate in `gg_moe_m`: `mt >= 0 && T <= 6*top_k && T >= 4*ne` (M<=6 tokens inside the
existing decode fall-through; dense band only). A new Metal-only row
`moe_gemm_ggml_dec256` declares the band. Real DS41 decode/prefill stay on the proven scalar
path, so the paired battery is parity-only (six contents byte-identical, decode identical).
Branch `night/109-decode-gemv`, base `mac/metal` @ `6298323f`; final gate **4089be1bce79128f** PASS on `3c5074d3`; no merge.

## What landed (diff)

- `libr4d/r4d_ds41_ggml_dec.metal` (new, 1050 L): own MSL header tables + `Gg<4>`/`Gg<6>`
  decoders copied from the ggml module (no edits to that file), `gg_dec_moe<T,BM=8,SG=8,f32,
  SW=33,BK=32,REL=0>` and the two kernels `gg_dec_moe_iq2_bf16` / `gg_dec_moe_iq3_bf16`.
  Grid `(ceil(N/128), T)` x 256 threads; grid y is the routed row and the block whose first row
  `off[e] == tg.y` owns expert e (binary search `off[]`, others exit); a block loops BM-row chunks
  of its expert range. Weights staged into threadgroup memory row stride 33 (33 floats = 33 banks
  → conflict-free stores; MPP accepts the odd stride; stride 36/32 are conflict-full or slower),
  x staged per slab; two `threadgroup_barrier`s per 32-K slab around `mm.run`. Strict
  `relaxed_precision=false` is essential: relaxed f32 matmul2d drops ~bf16 mantissa bits
  (bench error 4e-3); strict f32 matches `gg_dot`'s scalar chain bit-for-bit (bitdiff 0).
- `libr4d/CMakeLists.txt`: `r4d_ds41_ggml_dec.metal` in configure deps + generated
  `r4d_ds41_ggml_dec_metal_src.inc` (`kGgDecMslSource`).
- `libr4d/r4d_ds41_ggml_metal.mm`: `g_lib_dec` (own `MTLLibrary`, compile failure leaves legacy
  path), `g_pipe_dec[2]` (pipe slots 53/54), and the gate before the legacy decode return:
  `if (mt >= 0 && T <= 6LL * top_k && T >= 4LL * ne)` → launch `gg_dec_moe_iq{2,3}_bf16`
  grid `(ceil(N/128), T)`, groups, 256 threads.
- `libr4d/r4d_ds41_ggml.inc`: Metal-only (`#if defined(RAD_WITH_METAL) && RAD_WITH_METAL`)
  row `moe_gemm_ggml_dec256` (`cDs41GgMoeDec256`: M 1..6, K%256, iq2_xxs/iq3_xxs, token/sorted)
  with launch `r4d_rad_moe_gemm_ggml_gemv` (HIP row table unchanged).

## Row bench (Mac `~/m109`, real-f16-`d` iq2 blocks, random bf16 x, 12 interleaved rounds x 8
reps, median; `tensor` = strict f32 kernel, `base` = `gg_moe_bf16`)

DS41 shapes, M=1..6 tokens (top_k=6, ne=384, sparse active experts; N=4608 K=5120 gate_up iq2):

| M | T | active experts | base ms | tensor ms | speedup | bitdiff |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 6 | 0.1186 | 0.2323 | 0.51x | **0**/27648 |
| 2 | 12 | 7 | 0.1585 | 0.2838 | 0.56x | **0**/55296 |
| 4 | 24 | 14 | 0.2701 | 0.5228 | 0.52x | **0**/110592 |
| 6 | 36 | 21 | 0.3802 | 0.6917 | 0.55x | **0**/165888 |

`half`-weight variant (same form, `HALF=true`, BK=64 stride 66) is faster than strict f32
(0.558 ms at M=6 = 0.68x) but still loses to base, and differs on 10.3 % of bf16 outputs
(17029/165888) — dropped with the sparse band. BK=64/SG=4/128-thread/SW=32 variants were all
also slower at M=6 (0.56–1.24 ms); `gg_dec_moe` staging-only 0.45 ms vs base 0.38 ms shows the
8-row tile padding + smem staging is the limit, not MMA.

Dense routing band (gate: T >= 4*ne; ne=24, M=5 top_k=24, T=120, avg 5 rows/expert):

| shape | base ms | tensor ms | speedup | bitdiff |
|---|---:|---:|---:|---:|
| gate_up iq2 N=4608 K=5120 | 1.0782 | 0.8143 | **1.32x** | **0**/552960 |
| down iq2 N=5120 K=2304 sorted | 0.5562 | 0.4182 | **1.33x** | **0**/614400 |
| iq2 tiny fixture N=200 K=512 | 0.0492 | 0.0797 | 0.62x | **0**/24000 |
| iq3 tiny fixture N=200 K=512 | 0.0517 | 0.1445 | 0.36x | **0**/24000 |

(the tiny N=200 shapes have only 2 N-tiles x 24 experts = 48 blocks -> under-parallelised; the
full-width rows are the win. `half` dense-band variant was 1.63–1.64x but 10.3 % bitdiff.)

## kbench (Mac `~/m109f/snap`, `--kernels libr4d,libref`)

- `rows_ggml.rkb` 22/22, worst `1.824e-06`
- `rec97_nax_i8.rkb` 4/4, worst `7.390e-03`
- `rec93b_prefill.rkb` 16/16, worst `7.390e-03`
- No rec109 `.rkb` recorded: `--record-rows` over `rec97` rejects the native-block MoE cases
  (`its geometry changes a weight's shape`: the fixture stores WTAB u8 native blocks while the
  shape hook describes the logical f32 weight), and no skeleton model for a decode-band
  `moe_gemm_ggml` was available in the window. The new kernel is verified by the row bench
  (bitdiff 0 against `gg_moe_bf16`) rather than a fixture replay; a rec109 fixture needs a
  skeleton `.rad` with M<=6 dense-routing MoE (listed as an open item).

## Paired quiet battery (TF `:8000` frozen `SIGSTOP` pid 91151 for the pair, restored
`kill -CONT` -> metrics 200, `requests_running 0`; `qpre=qmid=qpost=maxq=0` both rows;
`:8020` killed after each; artifacts `~/m109f/warm/{b1,s1}.*`, host scratch `m109/`)

Base `b1` = `~/m106f/snap` (base code, held 325.62 GiB / elastic 159.23 GiB), slice `s1` =
`~/m109f/snap` (held 171.59 / 313.26) — b1 landed in the bad-budget memory state, s1 in the
good-budget state, so prefill ms is not paired; the decode path is identical by construction
(the gate is false at T=36, ne=384 because 36 < 4*384 = 1536).

| row | b1 tok/s | s1 tok/s | contents md5 |
|---|---:|---:|---|
| 29x37 | 42.19 | 42.06 | `390e9825` both |
| haiku | 19.97 | 20.05 | `b9744b10` both |
| 17x23 | 54.78 | 54.04 | `78fde286` both |
| hello | 27.14 | 26.66 | `a771e398` both |
| code | 53.44 | 52.20 | `c2f6cbc4` both |
| doc | 39.21 | 39.21 | `1ac81e4f` both |

All six contents byte-identical to each other and to m90/108. doc prefill 2337/2509.3 ms
(base, 325 GiB held) vs 2829.7 ms (slice, 171 GiB held) — memory-state swing of the unchanged
prefill rows; doc decode identical (128 / 3264.56 vs 3264.32 ms), other decode rows within
±2.3 % noise. **Parity-only** on the real DS41 band: the tensor path is parked on the dense
routing band where the row bench shows 1.32x, not on DS41's sparse decode.

## Files

- `libr4d/r4d_ds41_ggml_dec.metal`, `libr4d/r4d_ds41_ggml_metal.mm`, `libr4d/CMakeLists.txt`,
  `libr4d/r4d_ds41_ggml.inc`
- `docs/reports/109-decode-gemv.md`, `tasks/109-decode-gemv.md`, `MEMORY.md`

## Risks / open items

- The tensor path is **not active on DS41's own verify/decode** (gate `T >= 4*ne` excludes
  T=36/ne=384); the slice's +6 tok/s stretch is not reached. Making the sparse band win needs
  either a smaller-M tensor primitive (M<8 not accepted by `matmul2d`: static_assert M%8) or a
  non-staging matvec, or the dense-band gate to be revisited when a container with high
  rows/expert or higher `top_k` is served. `gg_moe_bf16` stays for sparse decode.
- BK=64 half variant and half weights are measured faster but lossy (10.3 % bf16 bitdiff);
  strict f32 was chosen for the bit-exact acceptance and 1.32x dense-band win.
- No rec109 fixture replay (open item above).
- `r4d_ds41_ggml_dec.metal` duplicates the iq2/iq3 tables and `Gg<4>/Gg<6>` (97 precedent);
  edits to those decoders must be mirrored in both files.
