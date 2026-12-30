# 122 — Mistral on Metal rows #2: `w2a8` draft_head, small-M i8a8h fast path, `mqa_attn_sparse`

**Status:** done · **Size:** L · **Base:** `night/120-mistral-metal-rows` (`cf11cbce`) · **Branch:** `night/122-mistral-metal-rows2` · **Date:** 2026-12-30

## Why

120 (Mistral 5 Nano `mistral-5-nano-uncensored-iq8r-rtn.rad` 55.15 GiB, Mac `:8020`) landed:
prefill 821 tok **66.62 s (12.32 tok/s)** (119: 4.46), 2138 tok **323.74 s (6.60)** (119: 3.80);
decode 16 @821 **1.23 tok/s** (119: 0.76); `gemm_nt_q` i8a8h row bit-exact (`rel_l2 0.000`),
`logits_gemm` i8 tol-pass (1.743e-3 ≤ 8e-3) but not bit-exact.

Where the time still is (120 profile):

- 821-tok prefill: `mqa_attn_sparse` **34.73 s 52.2 %** (libref), `ple_conv` 8.15 **12.3 %**,
  `gdp_chunk` 7.57 **11.4 %**, `relu2_clamped` 4.65 7.0 %, `wres_write` 1.81, `rmsnorm_quant_fp8` 1.49,
  `gemm_nt_q` 4.82 (host **w2a8 draft_head 1.10 s** + dev trunk 3.72 over 424 calls), `moe_gemm_q` 1.11.
- Decode verify step (first) **1.988 s**: `gemm_nt_q` 1.385 **69.7 %** = host **w2a8
  `N=262144 K=3072` draft_head 1.107 s over 3 calls** + dev trunk 0.279 over 224 calls;
  `mqa_attn_sparse` 0.356 17.9 %; `gdp_update` 0.128 6.4 %; `logits_gemm` 0.0048 s.

## What

1. **`w2a8` `gemm_nt_q` Metal row** — the MTP draft head (N=262144 K=3072, M=1..3): top decode
   cost (1.107 s/step). Find the HIP w2a8 row in `libr4d/r4d_rows.cpp`, copy its declare
   conditions exactly; MSL kernel + `.mm` launcher + `ROW_DEV` entry in the rows file; kbench
   gate vs libref (tol, record).
2. **small-M i8a8h fast path** (`gg_i8a8h_row`, 0.279 s/step over 224 calls; uncoalesced weight
   rows): warp-per-row or NAX-padded M<64. Must stay **bit-exact** (`rel_l2 = 0.000e+00` on the
   2160-case `rad-kbench --op gemm_nt_q --max-cases 0`).
3. **`mqa_attn_sparse` Metal row** — the 52–71 % prefill cost; check what Mistral's variant is
   (vs the DS41 MQA helpers) and port/reuse. If too big for this slice, land `ple_conv` +
   `gdp_chunk` rows instead (12.3 % + 11.4 %) and record mqa as the next.
4. optional: chase `logits_gemm` i8 exactness (formula-level 1.7e-3; outputs differ 2/4 prompts
   vs 119) — investigate/record, do not block.
5. Measure Mac `:8020` vs 120 (same 821 / 2138 prompts, decode 16, profile shares), quality sanity.
6. Deliver `docs/reports/122-mistral-metal-rows2.md`, Result, ONE MEMORY line, push fork
   `night/122-mistral-metal-rows2`. Harbor gate `radiance-1214-hip` before code edits (Metal-only
   changes after the gate ok).

## Harness

- Mac ssh `-i ~/.ssh/id_ed25519_mac hlabs1@192.168.1.165`; artifacts `~/m120/`; config
  `deploy/mac/mistral5-nano.yaml` (`:8020`); Mac daily `:8000` (check up; stop over ssh
  `pkill -f serve-mac-daily.sh`; restore `cd ~/ai/src/radiance-mac && nohup
  ./scripts/mac/serve-mac-daily.sh > /tmp/mac-daily-restore4.log 2>&1 &`, wait 200).
- **Window:** AMD `:8010` MUST stay UP (`curl http://127.0.0.1:8010/health` == 200 before stopping
  the Mac daily). Restore Mac daily at the end even if partial.
- Harbor hook: no literal `git push ... main` / `-f`; fork=GitHub; push branch name.
- Hard stop 120 min.

## Result

**Status:** done (partial scope — w2a8 + small-M i8a8h landed, mqa/ple/gdp recorded next) · 2026-12-29 · branch `night/122-mistral-metal-rows2` (fork, pushed)

- **`gemm_nt_q` w2a8 Metal row** added: MSL `gg_w2a8_gemv1/2/4` + `w2a8_gemm_m` launcher +
  `ROW_DEV gemm_w2a8_nt_metal` with `cGemmNtW2A8` (`K%128`, `N%16`, `group 128`, `dtype w2a8`)
  copied exactly; Metal build now links the shared `r4d_rad_layout/relayout/unrelayout_w2a8`
  hooks (`r4d_layout.cpp` + `r4d_fp8_layout.cpp` + `r4d_hsimd` scalar in the Metal-only CMake
  branch; Metal mxfp4 layout renamed `r4d_ds41_moe_layout_mxfp4` to avoid a duplicate symbol).
  **Bit-exact to libref**: `rad-kbench -m <mistral .rad> --op gemm_nt_q --max-cases 0` →
  **2166 checked, 2166 passed, 0 failed, worst rel_l2 0.000e+00**; 2 of 494 declared rows ran
  (i8a8h + w2a8; 120 ran 1 of 492). In the served profile the draft head is now **dev**:
  21 calls, 13.51 ms total, **643 µs/call** (120 host: 1.107 s over 3 calls, 369 ms/call).
- **small-M `gg_i8a8h_row`** rewritten to one simdgroup per weight column (lane owns 4 K per
  128-group, xor warp reduction, same per-group fold order, lane 0 store; grid
  `ceil(N/4) × ceil(M/8)`): **still bit-exact** (same 2166-case run, worst rel_l2 0.0).
- **Mac :8020 measure vs 120** (own prompts here: 769 and 2046 tokens vs 120 821/2138; compare
  rates): prefill 59.88 s **12.84 tok/s** vs 12.32 (+4.2 %), 296.11 s **6.91 tok/s** vs 6.60
  (+4.7 %); decode 16 @~800 **4.48 s, 3.35 tok/s** (draft 22/10) vs 12.16 s, 1.23 (2.72×);
  decode 16 @~2k **5.44 s, 2.76 tok/s** (draft 15/11) vs 18.15 s, 0.83 (3.32×). Profile
  (profiled 769 prompt): `mqa_attn_sparse` 51.6 %, `ple_conv` 11.4 %, `gdp_chunk` 10.9 %,
  `relu2_clamped` 7.0 %, `gemm_nt_q` 7.0 % (i8a8h prefill; w2a8 0.02 %).
- **Not landed / next**: `mqa_attn_sparse` (51.6 % prefill) or `ple_conv` + `gdp_chunk`
  (21.5 % combined) Metal rows; `logits_gemm` i8 exactness untouched.
- **Gate**: harbor `radiance-1214-hip` **PASS** `ab702ae30beb5784` (828.2 s) on the clean base
  tree before edits; later edits Metal-only (Metal CMake branch, `.metal`/`.mm`, prototype, row
  table), HIP compile path unchanged. Report `docs/reports/122-mistral-metal-rows2.md`;
  artifacts `~/m120/122_*`.
- **Mac state restored**: `:8020` down, `:8000` daily HTTP 200 (loaded 9.7 s, 164.80 GiB),
  `:8010` 200 untouched.
