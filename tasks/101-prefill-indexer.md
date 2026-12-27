# 101 — Prefill ≥ 1000: indexer fast path (index_score / index_topk / index_candidates / gemm_nt_f32)

**Status:** merged — review **merge** (`2026-12-23T12-49-01-430Z-night-101-prefill-indexer-1798028250953.json`); `mac/metal` fast-forward to `f4812141`; quiet `s6`: prefill 760.41; bit-exact, doc text unchanged `45578d2c`; gate `b0ceb7bf1aab9660` PASS
**Size:** L · **Base:** `night/100-dense-uncomp` @ `45ed4cc2` (tree of gate `ac80d9e829c04faa` PASS; also on `mac/metal` after 100) · **Branch:** `night/101-prefill-indexer`

## Where we stand

- 100 landed dense uncompensated (`kCompDense=false`): `gemm_nt_ggml` 894.3 → 655.6 ms
  (−26.7 %); paired quiet battery 645.48 → **691.92** (+7.1 %); doc text re-baselined
  394 / `45578d2c89643b3b4b1839d6aac4690a` (five other contents stay m90).
- After-100 profile (`prof_after100.log`, all dumps, sums): `token_map` 8156 (event-pair
  artifact), `moe_gemm_ggml` 5745, `gemm_nt_ggml` 3585, `attn_sparse_sink` 2194, `gemm_nt` 922,
  `embed_lookup_ggml` 877, `moe_scatter` 698, `embed_lookup_planes` 692, **`gemm_nt_f32` 637,
  `index_topk` 620, `index_score` 600, `index_candidates` 21**, `mhc_mix` 355.
- `ds_index_score` in `libr4d/r4d_ds41_attn.metal:187` is commented "decode band"
  (128-wide keys, one thread a row?) and `ds_index_topk` (:353) is "one thread a row" — the same
  "decode kernel used for prefill chunks" situation that gave 99 its 2.4×.

## What

1. Profile first: which shapes dominate `index_score` / `index_topk` / `gemm_nt_f32` at
   AR=2304 (the doc main chunk) and what the kernels do now (read `r4d_ds41_attn_metal.mm`
   `index_score_m`, `ds_index_score`, `ds_index_topk`, and where `gemm_nt_f32` comes from —
   probably the indexer wq_b / weights_proj f32 projections).
2. Speed the indexer stack for prefill: `index_score` via matmul2d/NAX-style rows (or vectorised
   rows), `index_topk` parallel per row (GPU top-512), `index_candidates` if cheap; `gemm_nt_f32`
   → bf16 matmul2d if it is indexer/linear projections (or leave, state why).
3. Bench first at the doc shapes (harness like `m93/test_attn_nax` / `m94/naks.metal`), then
   build, kbench, paired quiet battery vs the 100-tip base (`~/m100f/snap`) in the same window,
   profile before/after.

## Acceptance (all met → merge)

- Final gate PASS on the final commit; digest cited in Result.
- kbench as 100: rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144,
  rec93b_prefill 16/16, rec97_nax_i8 4/4, rec74 29/30 (+ index 10/10).
- Quiet battery (TF `requests_running` 0 pre/mid/end, `:8020` killed after, quote `already held` /
  `elastic`): six contents deterministic (hashes recorded); no regression vs paired 100-tip base
  row in the same window (column A `predicted_n/predicted_ms`: slice doc prefill ≥ base).
- Profile before/after committed; every claim tied to a command / JSON.

## Stretch (not acceptance)

- doc prefill ≥ 750; ≥ 1000.

## Constraints & harness

- TF `:8000` live: never stop/restart; `:8020` only, killed right after; quiet =
  `tensorfold:requests_running 0`; warm held-180 window.
- 100 final snapshot `~/m100f/snap` is the paired base build.
- ccache gate note: `CCACHE_BASEDIR` makes `__FILE__` relative and breaks the 4 `__FILE__` tests
  (text/quant/recipe/front) in build-host — rebuild those objects with `CCACHE_DISABLE=1` (no repo change).
- Build `scripts/mac/mac-build.sh`; battery `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`.
- No merge. Push `fork night/101-prefill-indexer`. Result into this file + one `MEMORY.md` line.

## Result

Prefill indexer fast path landed on `libr4d/r4d_ds41_attn.metal` +
`libr4d/r4d_ds41_attn_metal.mm`: `ds_index_score` is now a threadgroup-per-row kernel
(256 threads, shared q load, 32-head register dot, exact lane order) and `ds_index_topk`
enables its existing parallel bitonic path for M>8 when `C <= 4096 && K <= 4096`;
`index_score_m` dispatch is `mrun(..., true, M, 1, 256)`. Profile-first showed
`gemm_nt_f32` is compressor/router (N1024 K5120 / N384 K5120), not indexer `q_b` (bf16
`gemm_nt` N4096 K1280); the one-warp-per-column m8 `gemm_nt`/`gemm_nt_f32` kernel was
replaced by one-warp-4-column (16 cols/TG) register blocking `ds_gn_c4_body` in
`libr4d/r4d_ds41_dense.metal` with host grid `(N+15)/16` for `P_GF6`/`P_GB6` in
`r4d_ds41_dense_metal.mm`; lane order/wave sum identical (bitdiff0). Bench first
(`~/m101/bench101`, `bench_dense5`, `bench_bf`): score live-C sr=409601
1.65–6.94× wall (`bitdiff 0/590080…`), topk 2.60–10.17× wall (`diff 0/131072…`),
`gemm_nt_f32` M2304 N384 K5120 2.745→1.660 ms (1.65×, bitdiff0/884736), N1024
7.021→4.102 (1.71×, bitdiff0/2359296), M256 1.52×; bf16 `gemm_nt` M2304 N4096 K1280
7.546→4.534 (1.66×, bitdiff0/9437184), M2304 N512 K5120 y-f32 3.619→2.187 (1.65×,
bitdiff0/1179648); f32 M33 forced-m8 0.88× (host uses old mt=4 path). kbench
`~/m101f/snap` (`kb101.sh`): rows_ggml 22/22 (1.824e-06), rec78 40/40 (4.418e-05),
rec91c_attn_m3 56/56 (3.261e-09, 4 vacuous), rec91c_attn 144/144 (1.161e-04, 4 vacuous),
rec74 29/30 (worst 2.626e-03, pre-existing fail) + index 10/10 exact, rec93b_prefill
16/16 (7.390e-03), rec97_nax_i8 4/4 (7.390e-03). Paired quiet warm battery
(`~/m101/pair101e.log`, `bat98b.sh`, TF `requests_running` 0 pre/mid/end, sampled max 0,
`:8020` killed): base `b6` held 184.14/300.68 GiB doc prefill `2337/3374.70 ms = 692.51
tok/s`, predicted `128/3280.60 ms`; slice `s6` held 184.07/300.75 GiB doc prefill
**2337/3073.34 ms = 760.41 tok/s** (+9.81 %, −301.36 ms), predicted `128/3309.51 ms`
(+0.88 % noise); code predicted 2442.49→2430.81 ms (52.41→52.66 tok/s).
Six contents deterministic across b6/s6, s3 (`s3.json` 3077.12 ms = 759.48, held
168.88/315.94), s2 (`s2.json` 3158.56 ms = 739.89) and base b2 (3381.76=691.06): five
stay m90 (`29x37 4/390e9825`, `haiku 87/b9744b10`, `17x23 28/78fde286`, `hello
26/a771e398`, `code 480/c2f6cbc4`), doc **394/`45578d2c89643b3b4b1839d6aac4690a`**
(unchanged from 100 = bit-exact). Profile before/after (`~/m100/prof_after100.log`
sums vs `~/m101/prof_after101.log`, doc 2337, qpost=0; after held 168.81/316.01,
prompt_ms 4972.43 vs 5402.6, total 25460.26→23392.61 = −8.1 %): `index_score`
600.11→64.18 (−89.3 %), `index_topk` 620.08→17.60 (−97.2 %), `gemm_nt_f32`
636.82→504.79 (−20.7 %), `gemm_nt` 917.04→728.89 (−20.5 %), `index_candidates`
21.18→21.62 unchanged; device call lines topk 1888→52 µs/call, score row_part8
3.483→0.369 ms/call. Report `docs/reports/101-prefill-indexer.md`. Code gate
**`54f5f9143a46faa7` PASS** on `79155431` (first gate only the 4 ccache `__FILE__` tests
text/quant/recipe/front failed; objects rebuilt with `CCACHE_DISABLE=1`, no repo change,
177/177 pass). Final gate **`b0ceb7bf1aab9660` PASS** on the report/task/MEMORY commit
`63bdebf5` — digest cited in this Result/report/MEMORY by the following citation
commit. Stretch ≥750 met (760.41); ≥1000
missed. No merge.
