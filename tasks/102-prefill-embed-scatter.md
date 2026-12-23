# 102 — Prefill ≥ 1000: embed lookups + moe_scatter fast path

**Status:** merged — review **merge** (`2026-12-23T14-37-14-334Z-night-102-prefill-embed-scatter-1798035268119.json`); `mac/metal` fast-forward to `631b3fa8`; quiet `s1b`: prefill 792.59; bit-exact, doc text `45578d2c`; gate `bfba4c1791fa0206` PASS
**Size:** L · **Base:** `night/101-prefill-indexer` @ `f4812141` (tree of gate `b0ceb7bf1aab9660` PASS) · **Branch:** `night/102-prefill-embed-scatter`

## Where we stand

- 101 landed the indexer fast path: `index_score` 600.11 → 64.18 ms, `index_topk` 620.08 → 17.60 ms,
  `gemm_nt_f32` −20.7 %, `gemm_nt` −20.5 %; quiet 692.51 → **760.41** (+9.8 %), bit-exact (doc text
  `394/45578d2c` unchanged). Stretch 750 met, 1000 open.
- After-101 profile (all dumps, sums): `moe_gemm_ggml` 5745, `gemm_nt_ggml` 3585,
  `attn_sparse_sink` 2194, **`embed_lookup_ggml` 877**, `gemm_nt` 729, **`moe_scatter` 698**,
  **`embed_lookup_planes` 692**, `gemm_nt_f32` 505, `mhc_mix` 355 (token_map 8156 event-pair
  artifact; total 23392.61, prompt_ms 4972.43). The three bold ops + mhc are ~15 % of non-artifact.
- `embed_lookup_ggml` (`libr4d/r4d_ds41_ggml_metal.mm:564`) launches grid (E/8, M) over the GGUF
  row table; `embed_lookup_planes` (`ds_embed_lookup_planes`) and `ds_moe_scatter`
  (`libr4d/r4d_ds41_moe_metal.mm:152`) are next to it — inspect what they do at M=2337.

## What

1. Profile first: shapes/call counts at AR=2304 for `embed_lookup_ggml` (29 calls, 877 ms),
   `embed_lookup_planes` (40 calls, 692 ms), `moe_scatter` (800 calls, 698 ms), `mhc_mix` (355 ms).
   State what each is doing (row decode, routing scatter, …) and why it costs what it costs.
2. Speed the winners at the doc shapes: vectorised row decode / better thread layout / fewer
   redundant reads — same pattern as 99/101. Bench first, then build, kbench, paired quiet battery
   vs the 101-tip base (`~/m101f/snap`) in the same window, profile before/after.
3. Bit-exactness preferred (101 kept doc text identical); if a change drifts text, record the new
   six contents (len/md5) and say so.

## Acceptance (all met → merge)

- Final gate PASS on the final commit; digest cited in Result.
- kbench as 101: rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144,
  rec93b_prefill 16/16, rec97_nax_i8 4/4, rec74 29/30 (+ index 10/10).
- Quiet battery (TF `requests_running` 0 pre/mid/end, `:8020` killed after, quote `already held` /
  `elastic`): six contents deterministic (hashes recorded); no regression vs paired 101-tip base
  row in the same window (column A `predicted_n/predicted_ms`: slice doc prefill ≥ base).
- Profile before/after committed; every claim tied to a command / JSON.

## Stretch (not acceptance)

- doc prefill ≥ 800; ≥ 1000.

## Constraints & harness

- TF `:8000` live: never stop/restart; `:8020` only, killed right after; quiet =
  `tensorfold:requests_running 0`; warm held ~180 GiB window.
- 101 final snapshot `~/m101f/snap` is the paired base build.
- ccache gate note: `CCACHE_BASEDIR` makes `__FILE__` relative and breaks the 4 `__FILE__` tests
  (text/quant/recipe/front) in build-host — rebuild those objects with `CCACHE_DISABLE=1`.
- Build `scripts/mac/mac-build.sh`; battery `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`.
- No merge. Push `fork night/102-prefill-embed-scatter`. Result into this file + one `MEMORY.md` line.

## Result

`moe_scatter` is now a block-parallel stable counting sort (three kernels
`ds_moe_scatter_count`/`_prefix`/`_place` in `libr4d/r4d_ds41_moe.metal`; host scratch hook and dispatch in `r4d_ds41_moe_metal.mm`: B=ceil(T/512)=27 blocks, tpt=ceil(ne/32)*32,
scratch B·ne·2 int32); `embed_lookup_planes` uses NEON row decode in
`r4d_host_embed_planes` (`libr4d/r4d_ds41_ggml_metal_rows.cpp`; `E==256 && G==32 &&
ss==1` fast path, exact RTNE bf16, scalar/fallback untouched); `mhc_mix` adds a
bit-exact two-rows/TG fused kernel `ds_mhc_mix_r2` (`r4d_ds41_attn.metal` /
`_metal.mm`) for the no-scratch path (production split arm unchanged). Profile first
(`~/m101/prof_after101.log`: `embed_lookup_ggml` 877/29, `embed_lookup_planes`
692/40, `moe_scatter` 698/800, `mhc_mix` 355; warm `prof_warm_base2.log`): ggml
embed is memory-bound q6_K row decode (`(E/8=640,M=2304)`), kernel alone **0.136 ms**
(`bench_embed`) so 18.46→4.99 ms/call in profile is sync/page noise and code stayed
unchanged; planes is Engram PLE host gather (`n_vocab=768022850`, mapped rows, page
faults dominate) 30.83→18.91 ms/call; scatter is serial counting sort over
T=M·top_k=13824 slots ×43 sites 0.376→0.0346 ms/call (×10.9); mhc is fn-bandwidth
1.97 MB/row router with 20 iters, production scratch split arm ~0.84 ms/call unchanged.
Bench first (`~/m102/bench_final.log`): scatter T=13824 ne=384 **3.367→0.155 ms
(×21.7, bitdiff 0)**; inv 3.538→0.156 (×22.7); tiny T=6 parity x1.0; v2 one-thread
2.140 (×1.6) dropped; mhc rows2304 hc4 iters20 **0.951→0.545 ms (×1.75, bitdiff 0)**,
odd 2303 0.948→0.546 bitdiff 0, r4 ×0.66 dropped; planes M=49152 scalar **1.809→NEON
0.488 ms (×3.71)**, tab1 1.933→0.519, hash equal (`4eb32b4c`/`5fb80c1b`), nth=16
0.363 not wired. kbench `~/m102/snap` (`kbench_final.log`, `kb102.sh`; libr4d MD5
`acca2ae5515295936c63140555a521f7`, base `425bf40c`): rows_ggml 22/22 (1.824e-06),
rec78 40/40 (4.418e-05), rec91c_attn_m3 56/56 (3.261e-09, 4 vacuous), rec91c_attn
144/144 (1.161e-04, 4 vacuous), rec74 29/30 (2.626e-03, same pre-existing fail) +
index 10/10 exact, rec93b_prefill 16/16 (7.390e-03), rec97_nax_i8 4/4 (7.390e-03);
extra `kernels_moe.rkb --op moe_scatter` 20/20 (0.000e+00). Paired quiet warm
battery (`~/m102/pair102.log`, `pair102.sh`, TF `tensorfold:requests_running`
0 pre/mid/qpost, sampled max 0, `:8020` killed, stop=0): base `b1` held
174.28/310.54 GiB doc prefill **2337/3087.05 ms = 757.03 tok/s**, predicted
128/3312.80 ms; slice `s1` held 174.31/310.50 **2337/2975.49 ms = 785.42 tok/s**
(−111.56 ms, −3.61 %), predicted 128/3323.85; `s1b` held 174.32/310.50
**2337/2948.56 ms = 792.59 tok/s** (−138.49 ms, −4.49 %), predicted 128/3322.83.
Six contents byte-identical across b1/s1/s1b: five m90 (`29x37 4/390e9825`,
`haiku 87/b9744b10`, `17x23 28/78fde286`, `hello 26/a771e398`,
`code 480/c2f6cbc4`), doc **394/`45578d2c89643b3b4b1839d6aac4690a`** unchanged
from 101 (bit-exact). Profile before/after (`prof_warm_slice.log`, held 172.66 vs
base 174.30, call counts differ 381 vs 338): scatter **143.10→11.68 ms** (0.376→
0.0346 ms/call; device #256 3.645/9→#36 0.377/8 = 0.405→0.047 ms/call), planes
**554.92→302.52 ms** (30.83→18.91 ms/call), ggml embed 295.30→69.84 (unchanged code,
memory-state noise), mhc 73.38→72.08 (unchanged/noise), token_map 1507.6→−0.282
event artifact, total 5401.98→3235.17 (not matched window). Forcing `P_MIX2` at
rows≥32 (`prof_warm_slice2.log`, bit-exact, reverted) saved steady mhc but paid
51.6 ms one-time first dispatch on `#11` and gave no battery gain, so reverted.
Report `docs/reports/102-prefill-embed-scatter.md`. Code commit `10afbf92` gate
**`ebce1a28f58a62e8` PASS** (first gate only ccache `__FILE__` tests 69 text/84
quant/86 recipe (+103 front per note) failed; four objects rebuilt CCACHE_DISABLE=1,
177/177 pass, no repo change; 27.1 s 3 steps smoke-mac ok). Final gate
**`bfba4c1791fa0206` PASS** on the report/task/MEMORY commit `a937ee9c` — digest
cited in this Result/report/MEMORY by the following citation commit. Stretch ≥750
met (792.59); ≥800 missed by 7.4 tok/s; ≥1000 missed. No merge.
