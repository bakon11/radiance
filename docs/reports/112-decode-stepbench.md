# 112 — decode step-time bench + dense wide/short-K column lever

**Result:** measured the decode step's wall per family at T=6 on `5c87c81b` (profile + a direct
row bench of the real shapes): **`moe_gemm_ggml` 24.03 ms / 80 calls (30.7 %)** and
**`gemm_nt_ggml` 23.02 ms / 562 calls (29.4 %)** are the two co-biggest walls, then
`attn_sparse_sink` 5.62, `mhc_mix` 4.58, host `embed_lookup_planes` 3.82, `logits` 3.09; the
drafter pass is 135 launches / 7.0 ms of the 1,334-launch step. Every exact MoE restructure
benched regressed or tied (tensor 0.51×, warp-K 0.25×, 32-col block 0.70×, expert-owner 0.46×,
count-split/tg-table ~1.0×), so the one lever that cleared is on `gemm_nt_ggml`: a **column GEMV
kernel** (one thread an output column, all M rows in registers) gated to the wide/short-K verify
shapes — `32768×1280` engram_kv **1.58× q6_K / 1.55× q5_K** and the `129280×5120` logits head
**1.29×** — **−2.65 ms/step** predicted, **−4.01 % doc / −3.35 % code** in the paired quiet
battery with all six contents byte-identical. kbench floors unchanged (rows_ggml 22/22, rec78
40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144). Branch `night/112-decode-stepbench`, base
`mac/metal` @ `5c87c81b`, code commit `1a6f0743`, code gate **`b9f42d24a8976c8a` PASS** on `1a6f0743`, report gate
**`ce96ab96b5a85b35` PASS** on `90002ade`; no merge.

## Method (measure, not guess)

- Profile: `~/m112f/prof112.sh` (same as 110's `prof.sh`): doc prompt 2337, `max_tokens 4`, spec
  ON (`num-speculative-tokens: 5`), `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`,
  `RADIANCE_LAUNCH_PROBE=1`, `:8020`, `snap_base` (5c87c81b build). Artifacts host
  `~/.hermes/cache/scratch/m112/prof_base.log`, Mac `~/m112f/prof_base.log`. Held 203.08 GiB /
  elastic 281.76 GiB (daily `:8000` radiance resident, TF parked by 111).
- The per-op table's `total ms` deltas are noisy at this kernel mix (step 2→3 delta sums to 1529
  calls but 16 rows are negative timestamp artifacts, positive-sum 56.2 ms vs 37.1 ms the step
  before). Call counts / launch counts / geometries are solid; **ms/call comes from a direct row
  bench of the real decode shapes on the same build** (`~/m112f/bench112moe`, `bench112dense`,
  `bench112mhc`; sources `bench112*.mm` in host scratch): median over 5–8 rounds, warm buffers.
  `ms = calls × ms/call`; share is of the same-window quiet doc step **78.2 ms/step**
  (`b1` 3442.2 ms / 44 steps; 110's TF-free reference was 74.6 ms).

## Per-family decode wall at T=6 (base 5c87c81b)

| family | calls | launches | ms/call | ms/step | share |
|---|---:|---:|---:|---:|---:|
| `moe_gemm_ggml` (iq2/iq3 gate_up 4608×5120 + down 5120×2304, T=36 routed) | 80 | 80 | 0.300 | **24.03** | **30.7 %** |
| `gemm_nt_ggml` (562 calls, 15 geometries, M=6; g8 ×8 for 1024×4096) | 562 | 282 | 0.041 | **23.02** | **29.4 %** |
| `attn_sparse_sink` (mh4, ctx 2337; profile ms/call) | 43 | 43 | 0.131 | 5.62 | 7.2 % |
| `mhc_mix` (n=5120 hc=4 iters=20, split part_q+fin) | 86 | 172 | 0.053 | 4.58 | 5.8 % |
| `embed_lookup_planes` host (page-fault bound; profile) | 2 | 0 | 1.911 | 3.82 | 4.9 % |
| `logits_gemm_ggml` (129280×5120 q6_K, M=6) | 2 | 2 | 1.547 | 3.09 | 4.0 % |
| `moe_gemm_q` (drafter, mxfp4a8 N=4608/5120) | 6 | 6 | 0.255 | 1.53 | 2.0 % |
| indexer (`index_score` 8 + `index_candidates` 1 + `index_topk` 8) | 17 | 17 | 0.092 | 1.56 | 2.0 % |
| **measured big families** | **798** | **644** | | **67.24** | **85.9 %** |
| remaining 731 glue/tail calls + host advance / sync / launch gaps | 731 | 690 | | ~11.0 | ~14.1 % |

`moe_gemm_ggml` details (row bench, T=36 routed rows, AR=6, ne=384, 23 active experts):
gate_up iq2 `N=4608 K=5120` **0.3872 ms** (36 calls), gate_up iq3 **0.4147** (4), down iq2
`N=5120 K=2304` **0.2104** (36, sorted), down iq3 **0.2138** (4) → 24.03 ms (the profile delta
averaged 24.04 ms across the two step deltas — the bench matches).

`gemm_nt_ggml` details (M=6 `gg_warr_m6_bf16`; q6_K/q5_K/q8_0; 8-call g8 batches for N=1024):
1024×4096 q6 216 ×0.0149 (g8 `/8`) = 3.22, q5 104 ×0.0151 = 1.57; 5120×8192 q6 27×0.1229 = 3.32,
q5 13×0.1315 = 1.71; 5120×2304 q6 27×0.0411 = 1.11, q8 13×0.0466 = 0.61; 4608×5120 q6
27×0.0724 = 1.95, q8 13×0.0861 = 1.12; 1280×5120 q6 0.83, q5 0.40; 512×5120 q6 0.67, q5 0.34;
32768×1280 q6 27×0.1313 = 3.55, q5 13×0.1430 = 1.86; 25600×6144 q6 2×0.3844 = 0.77.

Draft / verify split (`RADIANCE_LAUNCH_PROBE`, steady steps 2–3, profiled host wall):
trunk/verify pass 0 **1,188 launches, 74.1–86.2 ms**; context pass −1 11 launches,
0.47–0.77 ms; drafter pass 1 **135 launches, 6.99–7.02 ms**; host advance 0 launches,
0.13–0.38 ms. So verify ≈ 91 % of the probe wall, draft ≈ 8.5 %, context < 1 %, advance ~0.3 %.

### Bench candidates that did not clear (what X would buy)

- **MoE iq2 gate_up 4608×5120 T=36** (base `gg_moe_bf16` 0.387–0.388 ms): K-split warp per routed
  row (32 lanes decode units into smem, lane 0 adds exact order) **1.58 ms (0.25×)** — the exact
  serial 640-add chain on 1 lane/warp loses 32× lane use; 32-column/8-unit block kernel
  **0.55 ms (0.70×)** — 40 barriers a group; per-expert owner thread (first row decodes once,
  loops its expert's rows, bitdiff 0) **0.84 ms (0.46×)** — serialising 2–5 rows in one thread
  collapses the long pole; iq3/down scale the same (0.26×/0.18×/0.51×). 109 tensor path 0.51×,
  m96 count-split/`tg` ~0.94–1.0×. The production scalar kernel is already at ~565 GB/s of its
  ~868 GB/s iq-stream ceiling; all restructures add more than the 1.57× weight-read saving.
- **mhc_mix** rows=6: split part_q+fin **0.0532 ms** vs single-launch `ds_mhc_mix` 0.0811 ms
  (r2 0.0943 ms) — the single-launch decode path is slower (768 threads vs 3888 warps).
- **gemm_nt_ggml `gg_mvb`** (threadgroup per output row) vs `gg_warr_m6`: slower on every big
  shape (32768×1280 0.169 vs 0.131; 5120×8192 0.297 vs 0.123; 1024×4096 0.0258 vs 0.0230).
- **Column kernel band**: 1 thread/output column with all M rows in registers is 1.58× faster on
  32768×1280, 1.29× on 129280×5120, 1.02× on 25600×6144, but **8× slower** on 1024×4096 and
  1.4–3× slower on 5120×8192 (only N/32 warps → under-occupied). Hence the narrow gate below.

## Lever landed — dense column GEMV for wide/short-K verify shapes

`libr4d/r4d_ds41_ggml_dec.metal`: `Gg<0..2>` (q8_0/q5_K/q6_K, copied from ggml.metal) +
`GgMatArgs`, `gg_col_body<T,M,F32>` / `gg_col_type` and 10 kernels `gg_col_m{2..6}_{bf16,f32}`.
One thread owns one output column `n`; it decodes each weight unit once and accumulates all M
rows in registers (`acc[M]`, `sv` per 8-value group, `acc[m] += sv` in gg_dot's (block, unit,
group) order). No smem, no barrier, all 32 lanes active through the serial chain — unlike
`gg_warr_row`, whose per-chunk 32-unit staging leaves only M lanes adding sums.
`libr4d/r4d_ds41_ggml_metal.mm`: `g_pipe_col[5][2]` created from the dec library (non-fatal if
missing), dispatch inside `gg_gemm_m` before the gg_warr M=2..6 branch:

```c
if (M >= 2 && M <= 6 && K <= 8192 && ty >= 0 && ty <= 2) {
    const bool col_gate = logits ? (N >= 65536 && K <= 5120)     /* 129280x5120 logits */
                                 : (N >= 16384 && K <= 2560);    /* 32768x1280 engram_kv */
    ... launch grid ((N+31)/32, 1) groups, 32 threads
}
```

Row bench (M=6, warm medians): 32768×1280 q6_K **0.1313 → 0.0832 ms (1.58×)**, q5_K
**0.1430 → 0.0921 ms (1.55×)**; 129280×5120 q6_K **1.5468 → 1.2003 ms (1.29×)** (f32 out).
Per step: 27×0.0481 + 13×0.0509 + 2×0.3465 = **−2.65 ms** (3.4 % of 78.2 ms).

Exactness: the column kernel reproduces the scalar `gg_dot` chain bit-for-bit (host reference on
the first differing random-weight sample returned the column kernel's `50652`, `gg_warr`'s
`50651`; `gg_warr_row` has 1-ulp fast-math reassociation around its smem sum). Against
`gg_warr_m6` the bench shows maxd 1–9 bf16 ulp on 0.04–0.07 % of random-weight outputs
(71/196608 for 32768×1280 q6, 84/196608 q5). kbench tolerance (gemm_nt bf16 8e-3 rel_l2) passes
and the paired battery contents are byte-identical; the gated shapes appear only at these N/K.

## kbench (`~/m112f/snap_slice`, `--kernels libr4d,libref`)

- `rows_ggml.rkb` **22/22**, worst `1.824e-06`
- `rec78.rkb` **40/40**, worst `4.418e-05`
- `rec91c_attn_m3.rkb` **56/56**, worst `3.261e-09` (4 vacuous)
- `rec91c_attn.rkb` **144/144**, worst `1.161e-04` (4 vacuous)

All identical to the 109/110 floors. No new row name (the kernels sit inside the existing
`gemm_nt_ggml` row), and the fixtures' shapes do not hit the N≥16384 gate, so no new fixture
was needed.

## Paired quiet battery (accepted pair b1/s1)

TF is **parked** by 111 (`~/m111/tf_parked.pid` 44928 `Ts`, 129 MiB) and `:8000` now serves the
daily Radiance; it was left untouched (no `kill -CONT`). `bat106.sh`, BIN/CFG from `~/m112f/
snap_base` and `~/m112f/snap_slice`, `:8020` killed after each row, no warmup, `tensorfold`
metrics absent → 0, `vllm:num_requests_running` 0 at both row endpoints; artifacts host
`~/.hermes/cache/scratch/m112/warm/`, Mac `~/m112f/warm/{b1,s1}.{json,quiet.json,log}`; UTC
14:58:27→14:58:55. Held **177.73 / 168.77 GiB**, elastic 307.12 / 316.08 GiB (9 GiB window gap;
pair 2/3 were discarded: LAN clients held `vllm:num_requests_running` at 1–3 during them).

| row | b1 tok/s | s1 tok/s | b1 ms | s1 ms | delta | contents md5 |
|---|---:|---:|---:|---:|---:|---|
| 29x37 | 43.74 | 43.68 | 68.6 | 68.7 | +0.14 % | `390e9825` both |
| haiku | 20.16 | 20.55 | 1140.8 | 1119.1 | −1.90 % | `b9744b10` both |
| 17x23 | 55.51 | 56.00 | 144.1 | 142.9 | −0.88 % | `78fde286` both |
| hello | 27.39 | 27.64 | 219.1 | 217.1 | −0.90 % | `9d9d58b4` both |
| code | 51.58 | 53.36 | 2481.8 | 2398.8 | **−3.35 %** | `c2f6cbc4` both |
| doc | 37.19 | 38.74 | 3442.2 | 3304.3 | **−4.01 %** | `6aa2c7bc` both |

(Tok/s = `predicted_n / predicted_ms × 1000`. `hello`/`doc` branch hashes differ from 110's
`a771e398`/`1ac81e4f` because spec-on output varies by boot (104); base and slice are identical
in the same window, which is the no-drift check.) Doc step 78.23 → 75.10 ms/step (−3.13 ms vs
−2.65 predicted; code also −2.60 ms/step over 32 steps). Prefill: doc 2972.8 ms (786.1 tok/s)
vs 2493.3 ms (937.3 tok/s), code 160.3 vs 150.8, haiku 228.2 vs 221.8, 17x23 156.3 vs 153.4,
hello 74.9 vs 73.0 — slice faster everywhere except 29x37's first-request cold prompt (295.5 vs
1760.7 ms, weights streaming from disk, both within the same 20 ms decode). No prefill
regression, noting the 9 GiB held window gap.

## Files

- `libr4d/r4d_ds41_ggml_dec.metal` — `Gg<0..2>`, `GgMatArgs`, `gg_col_body`/`gg_col_type`,
  `gg_col_m{2..6}_{bf16,f32}` kernels
- `libr4d/r4d_ds41_ggml_metal.mm` — `g_pipe_col`, pipeline init from `g_lib_dec`, gate in
  `gg_gemm_m`
- `docs/reports/112-decode-stepbench.md`, `tasks/112-decode-stepbench.md`, `MEMORY.md`

## Risks / open items

- **Not the single biggest wall by 1 ms:** the row bench puts `moe_gemm_ggml` 24.03 ms and
  `gemm_nt_ggml` 23.02 ms as the co-biggest walls; every bit-exact MoE restructure benched
  slower (table above), so the landed lever is on the dense wall. A MoE win needs either
  row-count-aware sharing with enough warps to hide the per-row exact-order sum, or a tensor
  primitive smaller than the 8-row `matmul2d` tile.
- The column gate is shape-specific (`N ≥ 16384 && K ≤ 2560`, logits `N ≥ 65536 && K ≤ 5120`);
  other dense shapes stay on `gg_warr_m<M>` and are bandwidth/occupancy-bound there (narrow-N
  column kernel is under-occupied: 32 threadgroups for 1024×4096).
- `gg_col` matches `gg_dot`; `gg_warr_row` differs by 1–9 bf16 ulp on 0.04–0.07 % of random
  weights (fast-math around its smem sum). Battery contents are identical on this window;
  logits f32 path was timed but not bit-diffed against `gg_warr_m6_f32` (covered by the six
  content hashes).
- Paired window: daily `:8000` radiance stayed resident (TF parked, not restored/continued) and
  held differed 177.73 vs 168.77 GiB; pair 1 was the only window with `vllm:num_requests_running`
  0 at both endpoints (pairs 2/3 had 1–3 LAN requests and were discarded).
