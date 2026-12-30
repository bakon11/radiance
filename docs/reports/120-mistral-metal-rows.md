# 120 — Mistral on Metal rows #1: `gemm_nt_q` i8a8h + `logits_gemm` i8 (+ gemm_nt/rmsnorm probe)

**Branch** `night/120-mistral-metal-rows` (fork) · base `night/119-mistral-metal` `6351a77e` · 2026-12-29
**Verdict:** `gemm_nt_q` i8a8h Metal row **added and bit-exact to libref** (`rel_l2 = 0.000e+00`,
2160/2160 cases). `logits_gemm` i8 Metal row **added**, passes its kbench tol 8.0e-3
(worst `rel_l2 = 1.743e-03`) but is **not bit-exact**, and served answers changed on 2 of 4 sanity
prompts vs 119 → the strict output-bit-exactness gate is **not met** (see §Exactness). The two
anomalous dev rows (`gemm_nt` 0.4 s/site, `rmsnorm` 168 ms/call) were fixed by moving their
container byte offsets into kernel args. Measured Mistral 5 Nano on Mac :8020 went from 119's
170.45 s / 532.06 s prefill (4.46 / 3.80 tok/s) to 66.62 s for 821 tokens (12.32 tok/s) and
323.74 s for 2138 tokens (6.60 tok/s); decode 16-token 12.16 s (1.23 tok/s) vs 19.64 s (0.76).

## Files changed (vs 6351a77e)

| file | +/- | what |
|---|---|---|
| `libr4d/r4d_ds41_ggml_i8.metal` | +240 | `GgI8A8Args`, `gg_nax_gemm_i8a8h` (simdgroup matmul2d 64×128×128, simdgroups<8>), `gg_i8a8h_row` (8-row warp/column), logits `gg_logits_i8` (serial per-output f32 chain, warp lanes = tokens) |
| `libr4d/r4d_ds41_ggml_metal.mm` | +134 | `i8a8h_gemm_m` / `logits_i8_m` launchers, pipes `g_pipe_i8a8h_nax`/`_row`/`g_pipe_lg_i8`; NAX path tg **256** (simdgroups<8>), row path tg 128 |
| `libr4d/r4d_ds41_ggml_metal_rows.cpp` | +57 | `ROW_DEV` `gemm_i8a8h_metal` (`gemm_nt_q`, dtype `i8a8h`, group 128) + `logits_gemm_i8_metal` (`logits_gemm`, vocab), layout hooks for the joined `i8lm.r128` head |
| `libr4d/r4d_plugin.h` | +3 | exported launcher prototypes |
| `libr4d/r4d_ds41_dense.metal` | +7/-1 | `DsDenseNorm` gains `xoff,woff,yoff`; `DsCastA` gains `yoff` |
| `libr4d/r4d_ds41_dense_metal.mm` | +12/-2 | `dense_rmsnorm_m`: offsets ride in args, `setBuffer:` offsets zeroed; `dense_gemm_m` cast: `yoff` in args, coffs zeroed |

## 1. `gemm_nt_q` i8a8h row — bit-exact

- Declare matches HIP `gemm_i8a8_nt_m16`/`gemm_i8a8_tiled`: `dtype i8a8h`, `group 128`, `K%128==0`,
  `M>=1`, `N>=16`; operands i8 acts + f32 x-scale per (row,128), i8 rotated weights + bf16
  w-scale per (row,128), bf16 C.
- Two paths: `M>=64 && N%128==0` → `gg_nax_gemm_i8a8h` (64×128×128 matmul2d, `execution_simdgroups<8>`,
  launched with **256** threads — the dead child's 128 was the rel_l2≈0.70 bug: half the simdgroups
  ran); otherwise `gg_i8a8h_row` (one thread a column, 8-row tiles).
- **kbench (Mac, mistral `.rad`)**: `rad-kbench --op gemm_nt_q --max-cases 0` → **2160 checked,
  2160 passed, 0 failed, worst rel_l2 = 0.000e+00** (bit-identical). 2160 cases include all trunk
  shapes M∈{1..512}, N∈{768…18432}, K∈{768…12288}.
- Per-call (kbench `--bench`, M/N/K): NAX path N=18432 K=3072 M=64 **91 µs**, M=512 **355 µs**;
  N=12288 K=3072 M=64 **64 µs**; small-M row path N=12288 K=3072 M=8 **1710 µs**, N=18432 K=3072
  M=8 **708 µs** (uncoalesced weight rows; see §Next). libref on the same machine ~30–80 ms/call
  (119 measured 0.5 s/call at 18 sites/3 calls).
- Served: the trunk sites now all resolve `libr4d` (`gemm_i8a8h_metal`); host-only `gemm_nt_q`
  left in the profile is only the MTP `w2a8` draft head (see §Shares).

## 2. `logits_gemm` i8 row — passes tol, not bit-exact (gate not met)

- Joined-planes i8 head only (codes i8 block 1×1, scale bf16/f16/f32 block 1×128, no transform);
  launcher refuses other encodings, so a plain bf16 head stays on libref as in 119.
- A first warp-per-row version (lanes split K, group sub×scale, warp sum) ran 1.0 ms@M=1,
  7.1 ms@M=8. It produced the same served answers as the current serial version but a second
  version (serial per output, lanes = tokens, k ascending single f32 chain, `#pragma clang fp
  contract(off)` applies) was written to chase bit-exactness; **both give kbench
  `rel_l2 = 1.69–1.74e-3` (max_abs 8.5–10.1e-3) on all 6 geometries M=1..32, passing tol 8.0e-3**.
  Serial timing: M=1 20.8 ms, M=8 14.0 ms, M=32 16.3 ms (vs libref ~1.47 s/call, measured 119).
- **Not bit-exact**: both very different f32 summation orders produce the same ~1.7e-3 error →
  the mismatch is term/formula level, not summation order; the exact source is unresolved
  (reference path `ref_logits_gemm`→`gemm_scaled_rows`→`ScaledRows.at=codes*scale` decoded f32
  then plain f32 GEMM read as equivalent; a double-accumulator probe failed to compile on Metal).
  Recorded honestly.
- Served quality (same prompts as 119, temp 0, reasoning_effort low):
  Paris ✓ (20 tok), 391 ✓ (21), `Red, green, blue` (46 tok vs 119 43), cash
  `...for quick access during emergencies or bank outages.` (72) vs 119 `...for easy access...` (72).
  3/4 content identical, 2/4 length/wording differ → **md5 bit-exactness gate vs 119 NOT met**
  (119's 760/2019 prompt texts were not archived, so comparison is on these 4 prompts; 119's
  answers came from libref logits, ours from the new row). A byte-exact logits row is needed
  before this gate can pass, or keep the row opt-in.

## 3. Probe: slowness of existing dev rows `gemm_nt` / `rmsnorm`

- Root cause for both: the **container byte offset rode in `setBuffer:offset:`** at GB-scale
  offsets (a page-map cliff: 0.4 s/site, 168 ms/call) instead of in kernel args as the dense GEMM
  already did since `3c3a7540`.
- One-line-class fix (same files, WIP): `dense_rmsnorm_m` puts xoff/woff/yoff in `DsDenseNorm`
  and zeroes the buffer offsets; `dense_gemm_m`'s f32→bf16 cast puts yoff in `DsCastA`.
- kbench `--op rmsnorm --op gemm_nt --max-cases 1 --bench`: **260 checked, 260 passed, worst rel_l2
  1.764e-4**; `rmsnorm` n=3072 ~**11 µs/call**, `gemm_nt` N=96 K=3072 **14–215 µs** across M.
- In the engine at 821-token prefill: `rmsnorm` 1.1 ms (119: 11.265 s) and `gemm_nt` 13.6 ms
  (119: 12.57 s); both disappear from the top-16 profile.

## 4. Measured on Mac :8020 (profiled arm; Mac daily stopped, AMD :8010 up 200)

Profiled config `deploy/mac/mistral5-nano.yaml` (port 8020, copied to `/private/tmp/mistral5-nano-prof.yaml`),
`RADIANCE_PROFILE_EVERY=1`, model `mistral-5-nano-uncensored-iq8r-rtn.rad` (55.15 GiB).
Our scene prompts are own prose (3 931 / 10 571 chars): they tokenised to **821** and **2138**
tokens (119's prompts were 760 / 2019 tokens — compare rates, not raw seconds).

| request | 119 | 120 | change |
|---|---|---|---|
| prefill 760→821 tok | 170.45 s (4.46 tok/s, 224.3 ms/tok) | **66.62 s (12.32 tok/s, 81.14 ms/tok)** | **2.76× tok/s** |
| prefill 2019→2138 tok | 532.06 s (3.80 tok/s, 263.5 ms/tok) | **323.74 s (6.60 tok/s, 151.4 ms/tok)** | **1.74× tok/s** |
| decode 16 tok @821 | 19.64 s (0.76 tok/s, draft 16/14) | **12.16 s (1.23 tok/s, draft 19/11)** | **1.62×** (accept differs) |
| decode 16 tok @2k | 21.80 s (0.689 tok/s, draft 17/12) | **18.15 s (0.83 tok/s, draft 20/9)** | **1.21×** |
| sayhi 17-tok prefill (prof) | 11.63 s unprof ttft | **3.14 s** | |

Profile deltas (per-request snapshots, cumulative-counter differences):

- **821-token prefill (66.52 s):** `mqa_attn_sparse` 34.73 s **52.2 %** (host libref), `ple_conv`
  8.15 (12.3 %), `gdp_chunk` 7.57 (11.4 %), `gemm_nt_q` 4.82 (7.3 %: host w2a8 draft_head 1.10 s
  + dev trunk 3.72 s over 424 calls), `relu2_clamped` 4.65 (7.0 %), `wres_write` 1.81 (2.7 %),
  `rmsnorm_quant_fp8` 1.49 (2.2 %), `moe_gemm_q` 1.11 (1.7 % dev), `wres_read` 0.75 (1.1 %),
  `had_quant_act_i8g` 0.66 (1.0 %), `kv_store` 0.25; `gemm_nt` **0.014**, `rmsnorm` **0.001**,
  `logits_gemm` **0.007** (2 calls). (119: gemm_nt_q 90.7 s/51.4 %, gemm_nt 12.57, rmsnorm 11.265.)
- **2138-token prefill (323.63 s):** `mqa_attn_sparse` 230.1 s **71.1 %**, `ple_conv` 24.1
  (7.4 %), `gdp_chunk` 20.4 (6.3 %), `gemm_nt_q` 17.16 (5.3 %: host 1.09 + dev trunk 16.06 over
  443 calls), `relu2` 11.9 (3.7 %), `wres_write` 4.66, `rmsnorm_quant_fp8` 3.85, `dsa_token_score`
  3.68, `moe_gemm_q` 2.23 (dev), `wres_read` 1.95, `had_quant_act_i8g` 1.76; `gemm_nt` 0.019,
  `rmsnorm` 0.002, `logits_gemm` 0.007.
- **Decode verify step (first, 1.988 s; 119: 5.4–6.4 s):** `gemm_nt_q` 1.385 s **69.7 %**
  (host **w2a8 `N=262144 K=3072` draft_head 1.107 s** over 3 calls + dev trunk 0.279 s over 224
  calls), `mqa_attn_sparse` 0.356 (17.9 %), `gdp_update` 0.128 (6.4 %), `relu2` 0.024, `act_mul`
  0.022, `row_topk` 0.018, `had_quant_act_i8g` 0.011, `wres_write` 0.010, `rmsnorm_quant_fp8`
  0.007, `moe_gemm_q` 0.0065, `logits_gemm` **0.0048** (1 call). (119: gemm_nt_q 2.85–3.27 s,
  logits_gemm **1.464 s**, mqa 0.34–0.65, rmsnorm 0.41.)

Where the remaining time is (plan order): (1) **loop of w2a8 draft_head** is now the top decode
cost (1.1 s/step) and host `gemm_nt_q` in prefill — a separate dtype (`w2a8`, MTP draft head),
next row; (2) small-M i8a8h row path (0.28 s/step; uncoalesced serial weight reads, could be
warp-per-row or NAX padded); (3) `mqa_attn_sparse` 52–71 % prefill; (4) libref `ple_conv`,
`gdp_chunk`, `relu2_clamped`, `wres_write`, `rmsnorm_quant_fp8`.

## 5. Exactness summary (what to record)

- `gemm_nt_q` i8a8h row: **bit-identical** to libref (rel_l2 0.000e+00 on 2160 cases).
- `rmsnorm`/`dense gemm_nt` offset fix: kbench 260/260 pass, worst 1.764e-4; values unchanged
  (only argument plumbing) except rounding unaffected — no served-output change.
- `logits_gemm` i8 row: **kbench tol pass (worst 1.743e-3 ≤ 8e-3), not bit-identical**;
  served outputs differ from 119 on 2/4 sanity prompts → strict md5 gate **NOT met**. Both
  kernels' summation orders give the same 1.7e-3 error; true formula mismatch unresolved.

## Evidence / state

- Gate: harbor `radiance-1214-hip` **PASS** digest `43bf9f8368399241` (810.7 s configure+build,
  ran on this worktree during the WIP commit; host-compiled sources unchanged afterwards — only
  `.metal`/`.mm` edited, Metal-only).
- Mac artifacts `~/m120/` (`serve120q.log` 17 MB profiled 821/2138+4 prompts, `q120_results.json`,
  `q120b_results.json`, `serve120r.log` sanity rerun), kbench logs `/private/tmp/kb120n.log`,
  `kb120_lge.log`, `kb120_bv*.log`, `kb120_rg.log`. Source parity: Mac `/Users/hlabs1/ai/src/radiance-mac`
  files synced + `cmake --build build --target libr4d -j8` each build; `/private/tmp/mistral5-nano-prof.yaml` profile copy.
- Final Mac state: `:8020` stopped (000), Mac daily restored via `scripts/mac/serve-mac-daily.sh`
  → `:8000` HTTP 200, `DeepSeek-V4.1-Flash loaded on card(s) 0 in 15.1 s, holding 164.80 GiB`,
  listening (kernel selection libr4d 3376 / same as the 18:56 daily); AMD `:8010` 200 throughout.
- Worktree: only this report + task Result + MEMORY line pending commit; branch tip after fixes
  `5e011400` (+ earlier `71eee5e9`, `c1d2e438`).
