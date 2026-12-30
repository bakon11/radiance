# 122 — Mistral on Metal rows #2: `w2a8` draft_head + small-M i8a8h (bit-exact)

**Branch** `night/122-mistral-metal-rows2` (fork) · base `night/120-mistral-metal-rows` `cf11cbce` · 2026-12-29
**Verdict:** The MTP 2-bit draft-head `gemm_nt_q` (`dtype w2a8`, N=262144 K=3072) is now a **Metal
row** and **bit-exact to libref**: `rad-kbench -m <mistral .rad> --op gemm_nt_q --max-cases 0`
reports **2166 checked, 2166 passed, 0 failed, worst `rel_l2 = 0.000e+00`**, 2 of 494 declared
rows ran (the i8a8h row and the new w2a8 row; 120 ran 1 of 492). The small-M `gg_i8a8h_row` was
rewritten to one simdgroup per weight column (coalesced) and stayed bit-exact in the same run.
Served on Mac `:8020`: decode 16 tokens dropped from 120's 12.16 s (1.23 tok/s) to **4.48 s
(3.35 tok/s)** at the ~800-token prompt and from 18.15 s (0.83) to **5.44 s (2.76 tok/s)** at the
~2k prompt (2.72× / 3.32×); prefill rate +4 % (12.84 vs 12.32 tok/s; 6.91 vs 6.60 at ~2k) because
`mqa_attn_sparse` (51.6 %), `ple_conv` (11.4 %) and `gdp_chunk` (10.9 %) are still libref host and
were not ported in this slice.

## Files changed

| file | +/- | what |
|---|---|---|
| `libr4d/r4d_ds41_ggml_i8.metal` | +137 | `gg_wsum`; `gg_i8a8h_row` rewritten (warp per column, lane owns 4 K, xor reduction, lane 0 store); `GgW2A8Args`, `gg_w2a8_body<MT>` and `gg_w2a8_gemv1/2/4` kernels |
| `libr4d/r4d_ds41_ggml_metal.mm` | +57 | `g_pipe_w2a8[3]`; `GgW2A8A`; `w2a8_gemm_m` launcher (M=1→gemv1, M=2→gemv2, else gemv4); i8a8h row grid `(N+3)/4 × ceil(M/8)` × 128 |
| `libr4d/r4d_ds41_ggml_metal_rows.cpp` | +14 | `cMetalGemmW2A8` copied exactly from HIP `cGemmNtW2A8`; `ROW_DEV gemm_w2a8_nt_metal` with `r4d_rad_layout/relayout/unrelayout_w2a8`; Metal MoE layout renamed `r4d_ds41_moe_layout_mxfp4` (another `r4d_rad_*` symbol cannot duplicate the shared header's) |
| `libr4d/r4d_ds41_moe_metal.mm` | +4/-2 | same rename of the Metal mxfp4 layout restatement |
| `libr4d/CMakeLists.txt` | +8 | Metal-only branch now compiles `r4d_layout.cpp`, `r4d_fp8_layout.cpp`, `r4d_hsimd.cpp` + `r4d_hsimd_lvl0` objects, so the w2a8 layout hooks are the shared `kernelcommon/rad_gpu_layout.h` ones (HIP branch untouched) |
| `libr4d/r4d_plugin.h` | +1 | `r4d_rad_gemm_w2a8_metal` prototype |

## 1. `gemm_nt_q` w2a8 row (MTP draft head) — bit-exact

- **Declare exact from HIP** (`libr4d/r4d_rows.cpp:2081` `cGemmNtW2A8`):
  `K%128==0`, `N%16==0`, `group==R4D_W2_GROUP` (128), `dtype=="w2a8"`. Row
  `gemm_w2a8_nt_metal` takes `K`, `N`, `group`, `dtype` constraints identically; no M bound (the
  kernel handles any M: 1/2/4-row variants, M>4 loops the 4-row tiles in grid.y).
- **Layout**: same bytes as the HIP row. Rather than copying the 2-bit tile packing, the Metal build
  links the shared host hooks (`r4d_rad_layout_w2a8` / `r4d_rad_relayout_w2a8` /
  `r4d_rad_unrelayout_w2a8` from `kernelcommon/rad_gpu_layout.h`) with `r4d_hsimd::w2a8_tile`;
  load-time relayout of the 300 MiB draft head at model load stayed fast (model ready 4.5 s).
  Linking those sources surfaced two upstream collisions, both resolved without behaviour change:
  `r4d_layout.cpp` references `r4d_rad_layout_i8_rowmajor` (defined in `r4d_fp8_layout.cpp`, added),
  and `r4d_ds41_moe_metal.mm` restated `r4d_rad_layout_moe_mxfp4` (renamed to
  `r4d_ds41_moe_layout_mxfp4`, same function pointer in the row).
- **Kernel** (`gg_w2a8_body<MT>`): one thread per vocabulary column `n`, tile row `r=n%16`. A
  packed block is 512 B per (16-row tile, 128-K group) = 32 lanes × 16 bytes; dword `d` at lane
  `lh*16+r` holds 16 two-bit fields, field `4q+hi+2h` = logical column
  `32d+16h+8hi+4lh+q` (the `w2_slot` formula, independently checked against libref in Python
  before the build). `quant_act_i8`'s step order swaps bits 2 and 3, so the four columns `q=0..3`
  of each dword/fragment lands on four consecutive activation bytes at
  `32d+16h+8lh+4hi+q`; the kernel extracts `(w >> 2s) & 0x03030303` (four codes at once) and reads
  one int32 of activations. Dot is exact int32 per 128-K group; fold is libref's order with
  `#pragma clang fp contract(off)`: `sub = (float)is - zp*asum[kb*mpad+m]`,
  `acc += (sub * xs[m]) * scale`. `ws` is the tile-major `(f16 scale, f16 -(1024+zero))` dword;
  `zp = -h2f(hi) - 1024`.
- **Launcher**: `w2a8_gemm_m` validates x i8 / xs f32 / y bf16 / asum f32, N%16==0, K%128==0,
  group 128, `r4d_contig(asum)` and `numel >= G*mpad`, binds 6 buffers at offset 0 (byte offsets
  ride in `GgW2A8A`), dispatches `(N+127)/128` threadgroups × `ceil(M/MT)` with 128 threads.
- **kbench gate**: `rad-kbench -m mistral-5-nano-uncensored-iq8r-rtn.rad --op gemm_nt_q
  --max-cases 0` → **2166 checked, 2166 passed, 0 failed, 0 skipped, 0 capped, worst rel_l2 =
  0.000e+00**; 0 memory violations; 2/494 rows ran (i8a8h + w2a8); libr4d launch 2.31 s,
  libref 132.59 s, load 1.58 s. (120's same command reported 2160 checked / 1 of 492 rows; this
  run resolves the w2a8 draft-head cases to the new row as well.)
- **Served profile**: `gemm_nt_q N=262144 K=3072 dtype=w2a8 #1808 mtp.draft_head.weight` is now
  a **dev** row, 21 calls, **13.51 ms total, 643 µs/call** — 120 had it host/libref at 1.107 s
  for 3 calls (369 ms/call) in the decode step.

## 2. Small-M `gg_i8a8h_row` — warp per column, bit-exact

- Old kernel: one thread per weight column, reading `wq[n*K + k]` down the row while neighbour
  threads jumped by `K` (uncoalesced; 120: 0.279 s/step over 224 calls).
- New kernel: one simdgroup per column. Lane `l` owns `k0 = g*128 + 4l .. +3` of each 128-group;
  the warp loads 128 contiguous weight bytes and 128 activation bytes per row per group. The
  int32 partial is reduced with `simd_shuffle_xor` (16,8,4,2,1; exact integer, same value on all
  lanes) then folded in the original per-group order `((float)dot * xs) * ws` with fp contract
  off; only lane 0 stores. Grid changed from `ceil(N/128) × ceil(M/8)` to
  `ceil(N/4) × ceil(M/8)` threadgroups (128 threads = 4 warps), same pipeline `gg_i8a8h_row`.
- **Bit-exact**: the same 2166-case run (all i8a8h small-M shapes among them) reports worst
  `rel_l2 = 0.000e+00`, so the rewrite changed nothing numerically. Prefill M>=64 still uses
  `gg_nax_gemm_i8a8h`.

## 3. Measured on Mac :8020 (daily stopped, AMD :8010 200 throughout)

Unprofiled serve `deploy/mac/mistral5-nano.yaml` (`mistral-5-nano-uncensored-iq8r-rtn.rad`,
55.15 GiB, ready 4.5 s). 120's scene prompts were not archived; this run used own prose from
`~/doc_prompt.txt` sliced to ~800 / ~2k tokens, so **compare rates, not raw seconds**.

| request | 120 | 122 | change |
|---|---|---|---|
| prefill ~800 tok | 66.62 s, 821 tok, **12.32 tok/s** | 59.88 s, 769 tok, **12.84 tok/s** | +4.2 % rate |
| prefill ~2k tok | 323.74 s, 2138 tok, **6.60 tok/s** | 296.11 s, 2046 tok, **6.91 tok/s** | +4.7 % rate |
| decode 16 tok @~800 | 12.16 s, **1.23 tok/s** (draft 19/11) | 4.48 s, **3.35 tok/s** (draft 22/10) | **2.72×** |
| decode 16 tok @~2k | 18.15 s, **0.83 tok/s** (draft 20/9) | 5.44 s, **2.76 tok/s** (draft 15/11) | **3.32×** |

Profiled request (`profile-ops: true` + `RADIANCE_PROFILE_EVERY=1`, same 769-tok prompt, 66.28 s
sum of per-op times) shares by op:

- `mqa_attn_sparse` 77 calls **34.20 s 51.6 %** (host libref, unchanged), `ple_conv` 7.57 s 11.4 %,
  `gdp_chunk` 7.19 s 10.9 %, `relu2_clamped` 4.67 s 7.0 %, `gemm_nt_q` 4.63 s 7.0 % (now i8a8h
  prefill; w2a8 is 13.51 ms), `wres_write` 1.69 s, `rmsnorm_quant_fp8` 1.54 s, `moe_gemm_q` 1.14 s,
  `gdp_update` 0.97 s, `wres_read` 0.74 s, `had_quant_act_i8g` 0.68 s, `kv_store` 0.28 s,
  `rmsnorm` 0.26 s.
- Decode speedup is the removed host draft head (1.107 s/step → ~2 ms) plus the coalesced
  small-M i8a8h row (not isolated separately because `profile-ops` alters step timing and only
  the prefill-dominated total was captured).

## 4. Not landed (recorded as next)

- `mqa_attn_sparse` Metal row (51.6 % of the ~800 prefill, 71 % at ~2k in 120) — head_dim 256,
  kv_dtype fp8_ds, 16 heads, one KV head; still libref host. `ple_conv` (11.4 %) and
  `gdp_chunk` (10.9 %) also remain libref host; either pair is the cheap next prefill win.
- `logits_gemm` i8 exactness: untouched.

## 5. Gate / state

- Harbor `radiance-1214-hip` **PASS** `ab702ae30beb5784` (configure 3.4 s + build 824.9 s = 828.2 s)
  on this worktree at the clean base tip before edits. All later edits are Metal-only: new files
  only in the `if(NOT RAD_HIP_FOUND)` CMake branch, `.metal`/`.mm`, `r4d_plugin.h` prototype, and
  the Metal row table; the HIP compile path is unchanged.
- Mac state restored: `:8020` down, `:8000` daily up HTTP 200 (DeepSeek-V4.1-Flash loaded 9.7 s,
  164.80 GiB, listening), `:8010` 200 untouched. Artifacts `~/m120/122_kbench.log`,
  `122_serve.log`, `122_serve_prof.log`, `122_probe.py`, `122_probe_results.json`.
