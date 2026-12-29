# 179 — 8-slot per-request decode: multi-row (M ≤ 32) shared-weight dense GEMV

**Branch:** `night/179-8slot-multirow` · **Base:** `main` @ `dacdfb39` (rc6) · **Rollback:**
`RADIANCE_GG_MROW=0` restores the chunk/tiled dispatch (default on = new `gg_mrow_*` kernels).

## Result (bar partial — kernel lands and pays; per-req 21 tok/s MISS)

Quiet `:8020`, same build, `max-num-seqs: 8`, BB L8 corpus 48 req (`probe_l8_ttft.py`):

| arm | ok | wall | agg tok/s | TTFT p50 / p99 | decode tok/s p50 (p90) |
|---|---:|---:|---:|---:|---:|
| 8 slots, `RADIANCE_GG_MROW=0` (paired off) | 48/48 | 206.5 s | 69.9 | 884 / 1193 ms | **12.92** (16.6) |
| 8 slots, new kernel (run A) | 48/48 | 200.2 s | 72.7 | 847 / 2819 ms | **13.23** (17.0) |
| run B | 48/48 | 191.7 s | 75.6 | 874 / 1202 ms | **13.05** (17.5) |
| run C | 48/48 | 193.6 s | 74.8 | 857 / 3266 ms | **13.34** (18.2) |
| (168b final `gg_tile` baseline) | 48/48 | 215.1 s | 67.6 | 988 / 2848 ms | 12.60 (17.0) |

Bar: per-request decode p50 ≥ 21 tok/s → **MISS** (13.05–13.34, +1–3 % paired / +5 % vs 168b);
agg ≥ 58 → **MET** (72.7); TTFT p50 ≤ 5 s / p99 ≤ 10 s → **MET** on the quiet runs
(847–874 ms / 1.2–3.3 s); no `cu` refusal in 2 consecutive
48-req L8 runs → **MET** (both 48/48, no refusal/error in either serve log); single-stream
decode no regress → **MET** (3/3 token md5 identical, ≤ 0.16 % slower, §4).

Kernel: `gg_mrow_q8/q5/q6_{bf16,f32}` (`libr4d/r4d_ds41_ggml.metal`, launcher
`r4d_ds41_ggml_metal.mm`): one warp per (output column, 8-row block) — one weight decode
serves 8 rows, rank's lane chain + 5-step xor tree are `gg_warr_row`'s, so every row matches
the chunk path to ≤ 1 ulp on 0.015 % of bf16 outputs (0 at K ≤ 1024; §4). At the greedy
M=32 band it cuts the dense GEMV family 83.0 → 45.3 ms/step (−45 %) and the kernel-sum step
197.2 → 153.3 ms (−22 %); at the probe traffic band it is ~1.35–2.2× faster per dense call
(§2–§3).

## 1. Step map — re-mapped at rc6, `:8020`, `--profile-ops` (32-step dump diff, ms/step)

Two bands matter this slice:

- **Greedy 8-stream load** (`~/m168/load.py`, temp 0, 8 × 300 tok): `draft-depth-lawless 3`
  keeps the verify band at **M = 32** (chunked sites issue 6.0 launches/call = ceil(32/6)).
- **Probe traffic** (`probe_l8_ttft.py` prompts, temp 0.7 / top_p 0.95 / top_k 20, 8 in
  flight): adaptive draft depth drops under sampling → the verify band is **M ≈ 13–18**
  (narrow chunked sites show 3.1 launches/call = ceil(M/6); wide N ≥ 16384 sites show
  2.1 = mix of tiled 1-launch steps (M ≥ 17) and 3-launch chunked steps (M ≤ 16)).

**Greedy M = 32, baseline (168b tiled dispatch on), total 197.2 ms/step:**

| family | ms/step | share | calls | launches |
|---|---:|---:|---:|---:|
| `gemm_nt_ggml` (dense GGUF GEMV) | **83.02** | 42.1 % | 562 | 3162 |
| `moe_gemm_ggml` (routed MoE gate_up + down) | **72.69** | 36.9 % | 80 | 80 |
| `gemm_nt` (drafter bf16 dense) | 13.14 | 6.7 % | 67 | 67 |
| `logits_gemm_ggml` (vocab head ×2) | **12.60** | 6.4 % | 2 | 2 |
| `mhc_post_collapse_rmsnorm_fold` | 7.85 | 4.0 % | 77 | 154 |
| `attn_sparse_sink` | 6.50 | 3.3 % | 43 | 43 |
| `moe_gemm_q` (drafter MoE) | 6.42 | 3.3 % | 6 | 6 |
| `moe_scatter_inv` | 2.22 | 1.1 % | 40 | 40 |
| rest (gemm_nt_f32, embed, mhc_mix, row_topk, …) | 5.76 | 2.9 % | | |

Which families scale with the per-slot row count T (the dense GEMV band):

- **`gemm_nt_ggml` is the T-scaling family — 83.0 ms at M=32**; per geometry: N=1024 K=4096
  q6_K 13.39 (216 calls × 6 launches), N=5120 K=8192 q6_K 11.11 (6 L), N=1024 K=4096 q5_K
  6.47 (6 L), N=4608 K=5120 q6_K 6.23 (6 L), N=5120 K=8192 q5_K 5.22, N=5120 K=2304 q6_K
  3.96, N=4608 K=5120 q8_0 3.19, N=1280 K=5120 2.59, N=512 K=5120 1.92, N=5120 K=2304 q8_0
  1.88, N=1280 q5_K 1.29, N=512 q5_K 0.91 — all chunked at **6 weight reads per call**
  (ceil(M/6)); the 168b-tiled sites are 1 launch/call but slow at the tile grid's efficiency:
  N=32768 K=1280 q6_K 14.16 (27 calls), q5_K 6.85, N=25600 K=6144 3.83. (The 168 report's
  "tiled 2.39 ms/step" for N=32768 K=1280 is not reproduced at rc6: measured 14.16 ms/step,
  same as chunked — both paths are used in the numbers below from the same build.)
- **`logits_gemm_ggml` 12.60 ms** at M=32: two calls (target + drafter head), 1 launch each
  (tiled, 6.2 ms/call, ~6.8 TFLOPS effective on the 2×-M-padded BM=64 tile).
- `mhc_post_collapse_rmsnorm_fold` (7.85), `gemm_nt` (13.1), `attn_sparse_sink` (6.5),
  `moe_gemm_q` (6.4) also scale with rows but are small; `embed`/`mhc_mix`/sampling are flat.
- **MoE (`moe_gemm_ggml`) 72.7 ms is NOT improvable by batching: it is already ONE launch
  per gate_up and per down** (`gg_slg_launch`, slice 149/158: slot-list build + indirect
  grid.z = nslots; 80 calls / 80 launches), and it runs at the expert-weight bandwidth floor:
  gate_up iq2 36 calls 42.5 ms for ~150 distinct experts × 6.08 MB = 912 MB/layer → **~773
  GB/s**; down iq2 22.2 ms for 456 MB → ~740 GB/s. T = M·top_k = 192 routed rows over ~151
  distinct experts (cnt ≈ 1.27/expert): each expert plane is read once per layer already.
  The task's "MoE slot loop shared-weight work" is the **shared expert**, which is a dense
  `gemm_nt_ggml` pair (N=4608 K=5120 gate_up q6/q8, N=5120 K=2304 down q6/q8, 15.3 ms at
  M=32) — covered by the new kernel.

**Probe traffic band (M ≈ 13–18), baseline total 107.1 ms/step:** `moe_gemm_ggml` 39.89
(37.2 %: gate_up iq2 23.45 ms at 36 calls → 517 MB/layer at **794 GB/s**; down 11.77);
`gemm_nt_ggml` 38.43 (35.9 %, chunked at 3 launches/call or tiled); `logits_gemm_ggml` 10.17
(9.5 %, 1.5 launches/call); `gemm_nt` 8.27; `mhc fold` 7.95; `attn_sparse_sink` 3.47;
`moe_gemm_q` 3.40; `sample_temp`+`sample_topk` 3.90 (host sampling); rest ~4. This is why the
bar is hard: at the probe band dense is only 36 % of the step and MoE (37 %) sits at
~790 GB/s; even a zero-time dense+logits leaves ~68 ms of a 107 ms profiled step.

## 2. Kernel — `gg_mrow_*` (M 7..32, one weight decode per 8 rows, one launch)

`libr4d/r4d_ds41_ggml.metal` + `r4d_ds41_ggml_metal.mm`. Dispatch in `gg_gemm_m`, before the
tiled/chunk branches: `M 7..32`, `K ≤ 8192`, `ty ∈ {q8_0, q5_K, q6_K}`, `logits` only q6_K
f32; `RADIANCE_GG_MROW=0` rollback. Grid `ceil(N/4) × ceil(M/8)` threadgroups of 128 threads
(4 warps a threadgroup).

- One warp per `(column n, 8-row block r0)`. Lane `l` owns the TensorFold chain of 32-value
  weight units `U = l, l+32, …`; per unit it decodes `wv[32]` once and runs the same 8-term
  group sums + `acc += sv` sequence for each of the 8 rows, then the same 5-step
  `simd_shuffle_xor` tree as `gg_warr_row`. So **one weight load/decode serves 8 rows**
  (vs 6 in `gg_warr_m6` chunks) and the whole band is one launch (vs `ceil(M/6)` = 6 at
  M=32, 3 at M=16).
- x loads use `uint4` (8 bf16 = one group) when `x_ld % 8 == 0` and the base is 16 B aligned;
  the alignment test is done once per kernel before the unrolled body (a per-row `if` cost
  1.9×: 833 → 441 µs/call at N=32768 K=1280 in the bench). The scalar fallback is exact.
- 4 kernels: `gg_mrow_q8_bf16`, `gg_mrow_q5_bf16`, `gg_mrow_q6_bf16`, `gg_mrow_q6_f32`; pipes
  `g_pipe_mrow[2][3]` (not part of `g_init_ok`; nil falls back to the old path).

Isolated bench (`~/m179/bench179.mm` + `ggml.metal`, 200 reps, µs/call; chunk = `ceil(M/6)`
`gg_warr_m*` launches, tile = engine's 168b dispatch):

| geometry | M | `gg_mrow` (rm8) | chunk (launches) | speed-up |
|---|---:|---:|---:|---:|
| N=32768 K=1280 q6_K | 32 | **459** | 686 (6) | 1.49× |
| N=1024 K=4096 q6_K | 32 | **37.9** | 100 (6) | 2.64× |
| N=5120 K=8192 q6_K | 32 | **270** | 458 (6) | 1.70× |
| N=4608 K=5120 q6_K | 32 | **159** | 271 (6) | 1.70× |
| N=5120 K=2304 q6_K | 32 | **107** | 183 (6) | 1.70× |
| N=129280 K=5120 f32 logits | 32 | **4131** | 6398 (6) | 1.55× (tiled 6200) |
| N=32768 K=1280 q6_K | 16 | **225** | ~304 (6+6+4) | 1.35× |
| N=1024 K=4096 q6_K | 16 | **19.8** | ~44 | 2.2× |
| N=5120 K=8192 q6_K | 16 | **144** | ~203 | 1.4× |
| N=129280 K=5120 f32 logits | 16 | **2070** | ~2842 | 1.37× |

Rejected variants (same bench): rows-per-warp 4 at M=32 (N=32768 543 µs) and 16 (584 µs,
and 76 µs at N=1024) lose to 8; scalar x loads 504 µs vs 441; a per-row vector/scalar branch
833 µs. `rm8` is kept for both bands.

**Engine profile after the kernel (greedy M=32, `--profile-ops`, same load): total 197.2 →
153.3 ms/step (−22 %).** Dense `gemm_nt_ggml` 83.02 → **45.34** (−45 %, launches 3162 →
562, every dense site 1 launch/call): N=32768 K=1280 14.16→11.03, N=5120 K=8192 11.11→6.75,
N=1024 K=4096 q6_K 13.39→2.48, q5_K 6.47→2.87, N=4608 K=5120 6.23→3.64, N=5120 K=2304
3.96→2.26, N=25600 K=6144 3.83→1.91; logits 12.60→10.36; MoE 72.69→70.51 (noise); fold/
attn/rest unchanged. (The probes below see a smaller gain because their band is M≈13–18,
where the chunk path only re-reads weights 2–3× not 6×.)

## 3. Paired 8-slot numbers (quiet `:8020`, same build, `probe_l8_ttft.py --levels 8 --requests 48`)

`~/m179/l8_{off_a,on_b2,on_c2}.json` (48 requests, 8 concurrent, BB L8 corpus, temp 0.7):

| arm | ok | wall | agg tok/s | TTFT p50 / p99 | queue p50 | prefill p50 | decode p50 (p90) |
|---|---:|---:|---:|---:|---:|---:|---:|
| off (`RADIANCE_GG_MROW=0`) | 48/48 | 206.5 s | 69.9 | 883.8 / 1192.8 ms | 422 ms | 489 ms | **12.92** (16.6) |
| on, run A (`l8_on_a`) | 48/48 | 200.2 s | 72.7 | 846.8 / 2819.5 ms | 387 ms | 484 ms | **13.23** (17.0) |
| on, run B (`l8_on_b2`) | 48/48 | 191.7 s | 75.6 | 873.6 / 1201.9 ms | 381 ms | 484 ms | **13.05** (17.5) |
| on, run C (`l8_on_c2`) | 48/48 | 193.6 s | 74.8 | 857.1 / 3266.4 ms | 363 ms | 486 ms | **13.34** (18.2) |

Paired: wall −5.6 / −7.2 / −6.2 %, agg +4.0 / +8.2 / +7.0 %, per-req decode p50
**+2.4 / +1.0 / +3.3 %** (168b 12.60 → 13.05–13.34). Step-time probes on the same build (8 streams × 300,
`/metrics engine_steps_decode_total` deltas; short-prompt traffic with ~1 tok/step, so
absolute tok/s is low and the step time is the metric): greedy ON 241.6 ms/step vs OFF
277.0 ms (−12.8 %, agg 30.3 vs 27.0); sampling (temp 0.7) ON 228.5 ms/step vs OFF 316.8 ms
(−27.9 %, agg 33.7 vs 21.8). The probe's decode gain (+1–3 % paired) is smaller than the step
probes because at the probe's M≈13–18 band the chunk path re-reads dense weights only 2–3×
(and the wide sites are already 1-launch tiled), while the step's other 60 % (MoE at
~790 GB/s, `gemm_nt`, fold, attn, host sampling) is unchanged.

## 4. Exactness and single-stream

- **Kernel-level vs the chunk path** (`bench179.mm`, bit compare vs `ceil(M/6)` `gg_warr_m*`
  launches at equal inputs): bf16 outputs differ in **0.015 %** of elements (156 / 1,048,576
  at N=32768 K=1280 M=32; 4/32768 at N=1024 K=4096; 0 / 2048 at K≤1024) and every difference
  is 1 bf16 ulp (`4808` vs `4809`); f32 logits differ in low bits on 44 % of entries (1-ulp
  fp32 class; same arithmetic order, Metal fp contraction across the unrolled 8-row block).
  Not bit-exact: state it as bf16/fp32 near-tie drift only. Arithmetic order is the chunk
  path's per row by construction (same unit chain, 8-term group sums, xor tree).
- **Single-stream decode unchanged** (`compare_tiled.py --mode m1`, 3 greedy 300-tok prompts,
  same build on vs off): token-id md5 identical 3/3 (`6cb97536`, `55451685`, `b2e5c399`);
  decode 43.55 / 46.69 / 47.77 vs 43.62 / 46.73 / 47.73 tok/s (**−0.16 / −0.09 / −0.08 %**,
  within the −1 % bar); prefill 279.5 / 315.5 / 315.3 vs (first-load outlier) / 316.1 /
  317.5 tok/s; M ≤ 6 never reaches the new gate (M ≥ 7), so the path is unchanged by
  construction. (md5s differ from 168b's `af700dd8`… because rc6 already carries 175's fold
  drift, not this slice; the paired on/off is the control.)

## 5. 48-request L8 ×2 — stability

`l8_on_b2` (48/48, wall 191.7 s, agg 75.6, TTFT p50 874 / p99 1202 ms) and `l8_on_c2`
(48/48, wall 193.6 s, agg 74.8, TTFT p50 857 / p99 3266 ms) ran back to back on the final
build: no `cu`-guard refusal, no error, no crash; serve logs have only the startup
`--control-vector ... refused` note. (`on_a` 48/48 wall 200.2 agg 72.7 p99 2819 ms is the
third clean run; the earlier `l8_on_b`/`c` pair was run while the gate's `mac-build.sh`
rsynced/built on the same Mac — both 48/48 too, but their TTFT p99 tails 8.0 s / 17.4 s were
disk/build interference on the queue wait; the quiet reruns are the reported pair.)

## 6. Verdict / what pays

Landed what pays: the M 7..32 multi-row shared-weight dense GEMV (bit-near-exact, rollback
`RADIANCE_GG_MROW=0`) cuts the greedy M=32 dense family 45 % / kernel-sum step 22 % and the
probe's paired 8-slot decode +1–3 % p50 (+5 % vs 168b 12.60) and aggregate +4–8 %, with
TTFT p50 0.85 s / p99 1.2–3.3 s on quiet runs and 48/48 ×2 no refusal. The 21 tok/s
per-request bar is **not reached** (13.2): at the probe traffic's M≈13–18 band the dense GEMV band is 36 % of the
step (new kernel takes ~10 ms of 107) and MoE is 37 % at ~790 GB/s of expert weight — the
remaining gap needs a tensor-core (half/bf16 MMA, non-exact) dense GEMV with ≤ 16-row tiles
and/or a MoE slot-kernel rewrite; noted for the next slice.

## Files changed

- `libr4d/r4d_ds41_ggml.metal`: `gg_mrow_body<T,F32,VEC>` + 4 `gg_mrow_*` kernels.
- `libr4d/r4d_ds41_ggml_metal.mm`: `g_pipe_mrow[2][3]` pipes, M 7..32 dispatch
  (`RADIANCE_GG_MROW=0` rollback).

## Artifacts (`~/m179/` on the Mac, host copy `~/.hermes/cache/scratch/m179/`)

`prof8_base.log`, `prof8_mrow3.log`, `prof_probe_off.log` (+ parsemap2.py maps),
`prof8_tiled_off.log`, `l8_{off_a,on_a,on_b,on_c,on_b2,on_c2}.{json,txt,serve.log}`,
`m1_{on,off}.json`, `step_{on,off}.log`, `steps_{on,off}.log`, `bench179.mm`, `mband*.mm`,
`ggml.metal` (variant set), `run_arm.sh`, `run_probe.sh`, `run_probe_prof.sh`,
`run_cmp.sh`, `runstep*.sh`, `load_samp.py`, `stepprobe*.py`, `mkvariants.py`.

## Gate, state

- Gate: **PASS `2c060031da0a132a`** on `6bf0e763` (`radiance-mac`, build-host after the known
  ccache `__FILE__` trap on `text_test`/`quant_test`/`recipe_test` objects rebuilt
  `CCACHE_DISABLE=1`; build-mac 5.1 s, smoke-mac ok). Docs follow-up (this report/task/MEMORY
  line) is re-gated on the final tip; see the task Result for the final digest.
- Mac: `:8020` killed, daily `:8000` left **down**, `:8010` untouched.
- Fork `night/179-8slot-multirow` pushed, verified `ls-remote == rev-parse HEAD`; **no merge**.
