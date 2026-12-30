# 124 — Mistral on Metal rows #4: `gdp_update` + `wres_read` / `wres_write` / `rmsnorm_quant_fp8`

**Status:** done — all four remaining profiled host rows moved to Metal `dev` rows; Mac `:8020`
prefill **304.35 tok/s @769** (2.81× vs 123) / **407.14 tok/s @2046** (3.21×), decode 16 tok
**15.86 / 18.37 tok/s** (1.93× / 1.99×), quality 4/4.

## Result

124 moved all four remaining profiled host rows (`wres_write`, `rmsnorm_quant_fp8`, `gdp_update`,
`wres_read`) onto Metal `dev` rows; `:8020` prefill **2.81× / 3.21×** and decode 16 tok
**1.93× / 1.99×** vs 123 (304.35/407.14 tok/s prefill, 15.86/18.37 tok/s decode), quality 4/4;
kbench bit-exact for `wres_write`/`wres_read`, tol-pass for `rmsnorm_quant_fp8`/`gdp_update`.

## Files changed

| file | +lines | what |
|---|---:|---|
| `libr4d/r4d_ds41_attn.metal` | +438 | `ds_wres_read_bf16` / `ds_wres_write_bf16` / `ds_rmsnorm_quant_fp8_bf16` / `ds_gdp_update_bf16` MSL kernels + helpers (`ds_rne16`/`ds_rnd`/`ds_coef`, `DsGdpUA`, `ds_sp20`) |
| `libr4d/r4d_ds41_attn_metal.mm` | +298 | `P_WRES_R`/`P_WRES_W`/`P_RMQ`/`P_GDP_U` pipes, `DsWresReadA`/`DsWresWriteA`/`DsRmQnA`/`DsGdpUA`, launchers `wres_read_m75`/`wres_write_m75`/`rmsnorm_quant_fp8_m75`/`gdp_update_m75` + C exports |
| `libr4d/r4d_ds41_ggml_metal_rows.cpp` | +35 | `cMetalWres`/`cMetalGdpUpdate` (declared from HIP `cWres`/`cGdpUpdate`) + `ROW_DEV_NOTUNE` rows for `wres_read_bf16_metal`, `wres_write_bf16_metal`, `rmsnorm_quant_fp8_bf16_metal`, `gdp_update_k128_bf16_metal` |

No HIP/ref/AVX changes; Metal-only files. MSL compiles at runtime (Mac).

## 1. Profile of the current build (769 prefill + decode)

123-build profile (pre-edit, `RADIANCE_PROFILE_EVERY=1`, `/tmp/123_prof.yaml`, p821) put the four
rows host-first in this order: `wres_write` 21.1% (504 calls / 1705.8 ms), `rmsnorm_quant_fp8` 18.0%
(700 / 1460.6 ms), `moe_gemm_q` 12.6% (already `dev`), `gdp_update` 10.2% (192 / 829.7 ms),
`wres_read` 8.9% (707 / 719.1 ms).

Post-124 profile (`RADIANCE_PROFILE_EVERY=1`, same p821, `~/m120/124_serve_prof2.log`, last table):
all four rows now appear with `site = dev`:

| op | site post-124 | calls (last table) |
|---|---|---:|
| `wres_write` | dev | 504 |
| `wres_read` | dev | 707 |
| `rmsnorm_quant_fp8` | dev | 700 |
| `gdp_update` | dev | 224 (verify/anchor) |

Remaining **host** rows in the post-124 769-token table (host-clock totals, reliable):
`row_topk` 136.5 ms (23 calls), `router_sigmoid_topk` 115.2 ms (219), `mul_weight` 79.6 ms (224),
`hc_enter` 20.5 ms (7), `embed_lookup` 15.3 ms (30), `kv_store_fp8ds` 10.3 ms (56).
`moe_gemm_q`, `gemm_nt_q`, `had_quant_act_i8g`, `rmsnorm`, `gdp_chunk`, `mqa_attn_sparse`,
`ple_conv`, `logits_gemm`, `moe_scatter_inv` are already `dev`. (Dev event-pair totals in this
profile show wrap/overlap artifacts — negative `total ms` on concurrent calls — so only host totals
and the `site` column are quoted.)

## 2. Metal rows landed

- **`wres_write`** (`n=3072 streams=3 max_forget=0.1`, optional `u2` absent): per-element scalar
  match to HIP `wres_write_bf16`: `U = u` or `round(u+u2)`, `beta = rnd(2*sigm(wl))`,
  `gamma = rnd(1 - mf*sigm(-rl))`, `kept = rnd(s_k * gamma_k)`, `s_k = rne(kept + U*beta_k)`.
  Allows `u2` tensor to be a null operand (0 data) like the model issues it.
- **`wres_read`** (`wres_read_bf16`): `out = sum_k s_k * beta_k` with the dual-`wres_write`
  logits (`du + rl`, `u2` path) from the HIP row; bit-exact vs libref.
- **`rmsnorm_quant_fp8`**: one threadgroup per row (256 threads), group-128 E4M3 quantised codes over
  BF16-rounded norm output, optional residual alias + optional bf16 `y`; scalar order matches HIP.
- **`gdp_update`** (`verify`, `state_form=anchor`, heads=24 head_k=128 head_v=64 householder=3):
  one threadgroup `(head, seq)`, `V*8` = 512 threads, 16 state columns/thread; fused 4-tap conv+SiLU
  applied to q/k/v (state slot from `acc`/`cstate`/`cidx`), fused `[a|b]` projection over `in_x`/`ab_w`
  K_in (warp per (token,row), 32-lane strided dot + `simd_sum`), L2 norm of q/keys, anchor replay from
  the `fac` slot factor records, anchor commit, Householder update + output + factor-record writes.
  Declared `cGdpUpdate` exact (`head_k=128`, `head_v 32..128 /32`, `householder 1..4`, heads, mode
  `prefill verify`, dtype bf16) — the kernel's fused conv/AB path assumes `V=64` (the model's shape and
  HIP `anchor_v64`); optional gate operands (`zg/gw/oq/os`) return `RAD_E_UNSUPPORTED` (absent on Mistral).

### Pitfalls fixed

- **MSL pointer address-space**: pointer parameters AND local pointer variables need an explicit
  `device` qualifier (`device const uchar*`, `device ushort*`); plain `const ushort*` is a compile error
  (`pointer type must have explicit address space qualifier`) that makes the whole Metal library fail
  to compile (kbench then silently runs libref only). Fixed all pointer decls in the 124 block.
- **`wres_write` launcher**: `if (!u2)` rejected the model's null `u2` operand -> first request 500;
  fixed to allow a null/absent `u2` while still requiring `u`, `wl`, `rl`, `st`.

## 3. kbench vs libref (`rad-kbench -m mistral-5-nano-… .rad --op <op> --max-cases 1`)

| row | checked | passed | skipped | worst rel_l2 |
|---|---:|---:|---:|---:|
| `wres_write` | 10 | 10 | 0 | **0.000e+00** (bit-exact) |
| `wres_read` | 10 | 10 | 0 | **0.000e+00** (bit-exact) |
| `rmsnorm_quant_fp8` | 10 | 10 | 0 | 6.903e-04 (tol-pass; E4M3 code scales) |
| `gdp_update` | 4 | 4 | 6 | 2.645e-05 |

`gdp_update` 6 skipped cases are the `mode=verify state_form=anchor` shapes (M=16..512) where the
**libref oracle itself refuses** ("shape this kernel does not serve") — not a row failure; the 4
checkable prefill shapes pass at 2.6e-5. The verify/anchor path was exercised end-to-end by the
served measurements below (304/407 prefill, 15.9/18.4 decode, 4/4 quality).

## 4. Mac `:8020` measurement vs 123 (same 769 / 2046-token prompts, unprofiled, AMD :8010 UP)

| prompt | metric | 123 | 124 | ratio |
|---|---|---|---|---|
| 769 tok | prefill | 7.10 s / 108.31 tok/s | **2.53 s / 304.35 tok/s** | 2.81× |
| 769 tok | decode 16 tok | 1.83 s / 8.22 tok/s (draft 19/10) | **0.95 s / 15.86 tok/s (draft 19/10)** | 1.93× |
| 2046 tok | prefill | 16.13 s / 126.84 tok/s | **5.03 s / 407.14 tok/s** | 3.21× |
| 2046 tok | decode 16 tok | 1.62 s / 9.24 tok/s (draft 17/9) | **0.82 s / 18.37 tok/s (draft 17/9)** | 1.99× |

Raw probe JSON: `p821` `{wall_s 3.48, prompt_ms 2526.68, prompt_n 769, prompt_per_second 304.35,
predicted_ms 945.48, predicted_n 16, predicted_per_second 15.86, draft_n 19, accepted 10}`;
`p2138` `{wall_s 5.84, prompt_ms 5025.28, prompt_n 2046, prompt_per_second 407.14, predicted_ms
816.63, predicted_n 16, predicted_per_second 18.37, draft_n 17, accepted 9}`. Targets from 123's
report were 108.31 / 126.84 prefill, 8.22 / 9.24 decode. `moe_gemm_q`, `gemm_nt_q`,
`had_quant_act_i8g` were already `dev` in the profile and unchanged.

Profiled re-check at 16 tok: wall 3.54 s, prefill 303.03 tok/s, decode 15.02 tok/s (profile overhead
now negligible since host rows are gone).

## 5. Quality sanity (`:8020`, greedy, `max_tokens` 200 — the model's reasoning block eats 16 tokens)

**4/4 correct** — Paris → `Paris`; RGB → `Red, green, and blue.`; 17×23 → `391`; steel-vs-feathers →
`Neither—they both weigh one kilogram.` No gibberish/refusal. (The 124-token prompt with `max_tokens`
16 returned empty `content` because all 16 tokens went to `reasoning_content`; quality prompts use
200.)

## 6. Gate / state

- Harbor gate `radiance-1214-hip` **PASS before edits** at base tree: digest `7abe310c076e54c3` (steps
  configure/build exit 0, ms 813872). Edits are Metal-only (`.metal`, `.mm`, `.cpp` row table); Mac
  build `cmake --build build --target libr4d -j8` exit 0 (build logs `~/m120/124_build*.log`).
- Gate after edits: **PASS** digest `55e3743ed341ed39` (incremental build, ms 1421, configure/build
  exit 0) on commit `81e6a247`.
- Mac daily restored: `:8000` HTTP 200 (`DeepSeek-V4.1-Flash`, 164.80 GiB, ~10–14 s load);
  `:8020` stopped (000); AMD `:8010` stayed UP HTTP 200 throughout.
- Artifacts: `~/m120/124_kb_wres_write.log`, `124_kb_wres_read.log`, `124_kb_rmsnorm_quant_fp8.log`,
  `124_kb_gdp_update.log`, `124_serve.log`, `124_serve_prof2.log`, `124_build3.log`; scratch
  `~/.hermes/cache/scratch/124/124_probe_unprof.txt`.
- Not landed: `logits_gemm` i8 exactness chase (unchanged, tol-pass 1.7e-3); remaining host ops
  `row_topk` (136.5 ms), `router_sigmoid_topk` (115.2 ms), `mul_weight` (79.6 ms), `hc_enter`,
  `embed_lookup`, `kv_store_fp8ds` are next-slice candidates.
- Fork branch `night/124-mistral-metal-rows4` pushed; `ls-remote == rev-parse` verified.
