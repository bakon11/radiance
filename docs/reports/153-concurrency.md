# 153 — concurrency: batch-shared decode step (partial)

**Base** `mac/metal` @ `45791068` (rebased from `21e556af` clean; 145/146/147/149/154 merged) ·
**Branch** `night/153-concurrency` · **Result: one lever landed, targets missed** (aggregate
39.1 vs 45, per-req 10.8 vs 30, N=1 unchanged, 8-stream TTFT/p50 and exactness not verified).

## Root cause (per-N step profile, quiet `:8020`)

Profile of the tip (`profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`; per-op family tables are
cumulative deltas per step). Window A = single request, 46 decode steps (`M=1`, draft never
engaged): **27.0 ms/step** family sum. Window B = 4 concurrent requests, 19 decode steps after
prefill (`T=24` rows, 4×6): **127.1 ms/step** family sum, wall ≈ 250 ms/step profiled, 2.5
tok/step per seq.

| family (ms/step) | N=1 (M=1) | N=4 (T=24) | ratio |
|---|--:|--:|--:|
| `gemm_nt_ggml` | 1.19 (65 calls) | **42.35** (476 calls) | 11× (per row) |
| `moe_gemm_ggml` gated/other | 6.26+3.01+1.57=10.8 | **49.48** (33.01 up + 16.47 down) | 4.6× (linear) |
| `logits_gemm_ggml` | 1.61 | **9.92** | 6× |
| gated MoE | (in gated) | 0.84 (6.3 calls) | — |
| mhc / embed / sampler / attn | 5.07 / 2.42 / 1.17 / 1.42 | 6.5 / 6.4 / 3.2 / 2.2 | 1.3–2.7× |

Hot `gemm_nt_ggml` shapes at N=4: `N=5120 K=8192 q6` 25.6 calls/step 7.41 ms (0.290 ms/call),
`N=1024 K=4096 q6` **170.5 calls/step** 6.16 ms (0.036), `N=32768 K=1280 q6` 21.3/6.15 (0.288),
`N=4608 K=5120 q6` 21.3/3.59, `N=5120 K=8192 q5` 12.3/3.83 (0.311), `N=1024 K=4096 q5`
82.1/3.41, `N=32768 K=1280 q5` 10.3/3.34, `engram_kv N=25600 K=6144 q6` 1.9/1.99 (1.05).

**Named cause:** the step already puts all sequences' rows in one op (`T = Σ rows = 24` at N=4)
— but the dense GEMM dispatch (`gg_gemm_m`, `r4d_ds41_ggml_metal.mm`) only has a shared-weight
band for **M ≤ 6** (`gg_warr_m{2..6}` / `gg_mv_rows`). **M 7..63**, the multi-stream decode
band, falls to `gg_dense_bf16`/`gg_dense_f32` — one thread per (N, M) element, so each row
decodes the weight again: N=4 dense family is 11× N=1, logits 6×. On top of that the wave ops
(`oa_wave` 8-group `gemm_nt_ggml8`, `qb_rope`, `qkv_wave`, `gated`) are schema-gated to M 2..6
and de-batch at T=24 into hundreds of separate launches (252 `N=1024 K=4096` calls = the 8
output groups of `attn_output_a` × ~31 layers). MoE is ~linear (4.6×) because 24 tokens route
to ~130 distinct experts vs ~30 at 6 tokens — per-expert weight reads, already slot-grouped by
149; not shareable across sequences without routing overlap.

## Lever (one, smallest)

`libr4d/r4d_ds41_ggml_metal.mm` (`gg_gemm_m`): new branch before the M≥64 tile block — for
**M 7..63, K ≤ 8192, ty 0..6** split rows into `ceil(M/6)` chunks of ≤ 6 rows and launch the
existing M ≤ 6 shared-band kernels at the chunk's row byte offset (`x + r0*x_ld*2`,
`y + r0*y_ld*(logits?4:2)`; c=1 → `gg_mv_rows` bucket; c=2..6 → `gg_warr_m{c}`, f32 pipes for
logits). Every chunk decodes a weight unit once for up to six rows instead of once per row.
Env rollback **`RADIANCE_GG_BATCH=0`** (default on). No arch/schema/kernel-text change — the
kernels exist. **Exactness:** `gg_warr` uses the 32-chain + 5-step-tree order while base's
`gg_dense` at M>6 is scalar order → chunked outputs are *not* bit-identical to base's M>6
output at u16; greedy text matches in this window's probes but a token-level diff was not
recorded. (N=1/M≤6 path is untouched.)

## Quiet `:8020` A/B (same window, same binary, `RADIANCE_GG_BATCH=0` vs default; `:8000` down)

Greedy (temp 0), 128-token unique prompts, streaming, 4 concurrent / single:

| arm | N=1 per-req (4 runs, med) | N=4 per-req med (3 rounds) | N=4 aggregate (3 rounds, med) |
|---|--:|--:|--:|
| base (`GG_BATCH=0`) | 35.7 / 43.6 / 47.2 / 43.5 → **43.55** | 8.9 / 9.0 / 8.15 → **8.8** | 32.3 / 32.1 / 30.0 → **32.1** |
| slice (default) | 34.6 / 46.9 / 43.4 / 42.0 → **42.7** | 10.85 / 10.5 / 10.5 → **10.75** | 37.7 / 39.1 / 40.2 → **39.1** |
| delta | −1.95 % (noise; path untouched) | **+22 %** | **+21.8 %** |

Secondary (temp 0.7, 96-token, one round each): base per-req med 9.2 agg 34.2; slice med 11.8
agg 41.8 (+28 % / +22 %).

Accounting: dense+logits = 52.3 of 127.1 ms/step (41 %); chunking cuts intrinsic weight
traffic ~6× but adds 3 launches per call (476 → ~1904 launches) → ~22–27 % step reduction =
1.22–1.28×, matching. MoE 49.5 ms (39 % of step) is untouched and linear in N.

## Acceptance (honest)

- Root cause named from per-N step profile: **yes** (table above; N=8 not re-profiled this window).
- Aggregate ≥45 tok/s at 4 streams: **39.1 — missed (−13 %)**, stretch 60 missed.
- Per-req ≥30 tok/s at 4: **10.75 — missed** (from 8.8 base; RC1's 12.9 was temp-0.7 seed noise).
- 8-stream TTFT p50 ≤3 s: **not measured this window** (base RC1 9.8 s; not addressed by this
  lever — likely admission/`max-num-seqs: 4` queueing, unconfirmed here).
- N=1 not worse >2 %: **pass** within noise (42.7 vs 43.55; M ≤ 6 path unchanged).
- Per-sequence outputs exact vs base N=2/4: **not verified bit-identical** (`gg_warr` tree vs
  `gg_dense` scalar association; greedy text compared informally only).
- kbench (built .so on the Mac, `rad-kbench --all-rows`): rec78 40/40, rec93b_prefill 16/16
  (1.886e-2), rec97_nax_i8 4/4, rec113_dec256 8/8, rec116_slots 8/8, rec121_attn_dec 8/8,
  rec122_glue 64/64, rec138_fuse 14/14, rec138_pcn_hc3 4/4, rec140_attn_dec 12/12 (2 vacuous),
  rec141_fuse 14/14, rec145_index_gather 80/80 exact; `data/kernels.rkb` 824 checked 821 passed
  (the same 3 pre-existing: rope_table_f32, sample_penalties ×2); rows_ggml / rec91c_attn / m3 /
  rec74 fixtures not in this tree (as 149).

## Next levers (not taken; time)

1. M 7..63 wave/gated ops (`gemm_nt_ggml8` o_a 252 calls/9.57 ms, `qb_rope`, `qkv_wave`,
   `gated`) — extend schema caps + chunk the hosts; kills call inflation AND gets shared band.
2. MoE 49.5 ms (4.6× linear) dominates what remains — needs cross-sequence expert sharing or
   per-expert weight reuse; not addressable by row chunking.
3. 8-stream TTFT: admit 8 (max-num-seqs) / chunked-prefill fairness.

Files: `libr4d/r4d_ds41_ggml_metal.mm` (only code file changed).


## Gate + push

Gate **`0bd00228dcc29793` PASS** on `f6873a46` (`radiance-mac` 677.7 s: build-host 202 tests,
build-mac 5.05 s, smoke-mac `radiance-on-mac-ok`; evidence `2026-12-27T11-02-58-571Z-radiance-mac-0bd00228dcc29793.json`).
Fork `night/153-concurrency` pushed so `ls-remote` == `rev-parse` = `f6873a46` (the old stale ref
`4af0ce11` was deleted and re-created, no `-f`). `:8020` killed, `:8000` daily restored once from
`~/ai/src/radiance-mac-daily` + smoke `back online.`, lease `mac_free_153` touched. **No merge.**

Docs tip `dc9fe35e` (this addendum + kbench lines) re-gate **`34db1a2bd5211bfb` PASS**
(27.9 s: build-host 22.7 s, build-mac 5.0 s, smoke-mac 0.14 s).
