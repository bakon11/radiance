# 112 — Fresh profile-ops at 130k on the promoted chunk-12k daily (prefill + decode)

**Status:** complete — one daily-down `:8011` profile-ops window on the CURRENT freeze
`ds41-1214-v2140-ced-chunk12k-pool-20261229` (`eebb369678e1eae9…`, chunk 12 288 +
`prefill-span: 2` + `host-pool-mib: 80 000`), same freeze binary. **P1 130k (spec OFF)** profiled
wall **26 759.6 ms**, bit-exact (`text_sha256 ff4bad565851cbeb…`, `req_sha256 0abe58c8…`,
130 013 tok, `cached: 0`), 4 rank tables → 4-rank total **106 451.6 ms** (26 612.9 ms/rank).
Top-4 ops: `gemm_nt_ggml` **21.83 %** (covered 87), `index_score` **19.77 %** (99/100 touched it;
the only ≥10 % op outside the five campaign ports), `moe_gemm_ggml` **18.31 %** (covered
89/89b), `all_reduce` **12.92 %** (ar_oneshot 91/93 kernel; collective → engine fusion); the
next untouched ops are sub-10 % (`mhc_mix` 5.31 %, `attn_sparse_sink` 4.94 % covered 79,
`mhc_post_collapse_rmsnorm` 4.57 %, `index_topk` 2.56 %). **P2 decode (spec ON, 48 tok ×3)**
profiled 37.34 / 43.165 / 44.535 tok/s (median **43.165**, profile sync overhead — not
comparable with the unprofiled 60.54), 4-rank table **12 291.6 ms** (3 072.9 ms/rank) over 75
passes (3 requests → 3 prefill + 72 spec-decode steps = 2.0 accepted tok/step): `gemm_nt_ggml`
22.10 %, `moe_gemm_ggml` 21.51 %, `ar_mhc_post_collapse_rmsnorm` 11.14 % (90), `all_reduce`
8.56 %, `attn_sparse_sink` 7.22 % (79), `moe_gemm_q` 5.04 % (untouched drafter MXFP4) — **no
untouched ≥10 % op on decode**. **Recommendation for 113:** `index_score` at 130k prefill
(19.77 %; 99/100's block-8 skip covers only 2.60 pp of it, 17.16 pp is the no-block `row_part`
path: ratio-1 6.83 % @3.47 ms/call + ratio-2 10.33 % @1.75 ms/call), with engine fusion of the
12.92 % `all_reduce` share as the alternative. Daily `:8010` restored (READY 25 s) + watchdog
active; no merge.

**Branch:** `night/112-profile-130k` · **Base:** `night/111-chunk-pool` (`eea76233`) ·
**Date:** 2026-12-29 · **Size:** S.

## Arms & harness

Window on this box (AMD 4×R9700), `:8011`, daily `:8010` down inside `window-down.sh` and restored
by trap. Freeze binary `ds41-1214-v2140-ced-chunk12k-pool-20261229/radiance`, sha256
`eebb369678e1eae9f6a6544c022b9ef5123e057aa19060e50850f66fbd881571` (27 467 944 B), same
`home/`. Both arms boot the same freeze with `daily-host.yaml` copied to `port: 8011`
(`host: 127.0.0.1`) + `profile-ops: true` under `models.DeepSeek-V4.1-Flash`.

| arm | config diff from `daily-host.yaml` | probes |
|---|---|---|
| P1 130k exact | host 127.0.0.1, port 8011, `profile-ops: true`, `num-speculative-tokens: 0`; `draft-expert-placement: host` **dropped** | 110's fixed 130k prompt (130 013 tok) 1 rep, `max_tokens: 16`, temp 0 → graceful dump |
| P2 decode | host 127.0.0.1, port 8011, `profile-ops: true`, spec ON as daily (`num-speculative-tokens: 5`, `draft-expert-placement: host`) | 48-token decode ×3 (`decode.py`, same prompt as 110) → graceful dump |

Boot facts both arms: `chunk geometry: quantum 16 (attn block 16, state chunk 1), checkpoint
interval 12288, max_tok 12288 -> prefill chunks of at most 12288`; `W --prefill-span 2 does
nothing: --max-num-batched-tokens 12288 holds one checkpoint interval of 12288 tokens, and a span
of 2 needs 24576`; `ced=1 cut=20 n_layer=40 kv_max=20`; `:8011` health
`{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}` before every probe.

Harness notes (cost time; kept for reuse):
- **Shutdown:** one `kill -TERM <radiance pid>` → graceful `~Engine` dump, 4 rank tables per arm.
  Never `systemctl --user stop` (second SIGTERM → `SA_RESETHAND` skips `~Engine`, 0 tables — 105).
- **P1 boot gotcha:** daily YAML + `num-speculative-tokens: 0` with `draft-expert-placement: host`
  still present fails boot with `E --draft-expert-placement host: this model declares no draft
  head with routed experts` → `E startup stopped: invalid argument`. Dropped that line (like
  111's spec-OFF arm) → boots clean. First P1 attempt (02:56) hit this; fixed run 03:03–03:05.
- **P2 table shape:** with 3 requests the engine printed a cumulative table at each request
  boundary + the exit dump (12 `per-op timing, rank` headers = 3 sets × 4 ranks). The **last**
  per-rank table is the full 3-rep cumulation (75 passes; `moe_gemm_ggml` 6 000 calls/rank); the
  earlier snapshots are partial (2 720 → 5 280 calls/rank) and must not be summed twice.
  `summarize_ops.py` takes the last table per rank.
- Window: P2 02:56–02:58, P1 03:03–03:05; two restore cycles (first after the P1 boot fail),
  restore at 03:05:33: READY 25 s, `:8010` `/health` ok resident, watchdog timer active/enabled.

## Sanity

- **P1 hashes:** `req_sha256 0abe58c8d915ea252ce0692594d0488fe42e1c9eb2f358f89bab20a43e656cda`,
  `text_sha256 ff4bad565851cbeb9a22394e664180984d53a9d59f0e23b7e62fb015d55907e6` — identical to
  110/111's fixed 130k prompt (`prompt_tokens: 130013`, `completion_tokens: 16`, `cached: 0`).
- **P1 call counts:** 130 013 = 10 × 12 288 + 7 133 → 11 prefill chunks; 27 passes = 11 prefill +
  16 decode → `moe_gemm_ggml` 8 640 / 4 = 2 160/rank = 27 × 80 (40 layers × gate_up+down);
  `mhc_mix` 2 160 = 27 × 80; `attn_sparse_sink` 1 080 = 27 × 40. Wall 26 759.6 ms vs 111 B1's
  unprofiled 26 312.7 ms (+1.70 %; profile-ops syncs, spec says not comparable with unprofiled).
- **P2 call counts:** 75 passes = 3 prefill (21 tok) + 72 spec-decode steps; 144 completion tokens
  / 72 = 2.0 accepted tok/step → `moe_gemm_ggml` 24 000 / 4 = 6 000/rank = 75 × 80;
  `moe_gemm_q` 1 800 / 4 = 450 = 75 × 6 (drafter's 3 layers × 2). Decode text `49e6c383…`
  (48 tok ×3), `req_sha256 8817ea7f…`. Profiled 37.34 / 43.165 / 44.535 tok/s (median 43.165,
  wall 1.2855 / 1.1120 / 1.0778 s) — profile sync overhead only, not a decode claim (unprofiled
  daily 60.54 tok/s).
- **P1/P2 consistency:** both arms same chunk geometry (max_tok 12 288, interval 12 288, span
  2 no-op, CED on, arena ~5.78–5.80 GiB/card, host pool 80 000 MiB + 1 722 MiB drafter on P2).

## P1 — 130k cold prefill (spec OFF), 4-rank sum 106 451.6 ms (26 612.9 ms/rank)

Top-10 ops, share of the arm's 4-rank total:

| # | op | calls (4-rank) | ms (4-rank sum) | share | µs/call | class |
|---:|---|---:|---:|---:|---:|---|
| 1 | `gemm_nt_ggml` | 34 864 | 23 243.0 | 21.83 % | 667 | covered — 87 (dispatch-table M1 rows) |
| 2 | `index_score` | 10 288 | 21 040.9 | 19.77 % | 2 045 | **candidate ≥10 %** — not in the five campaign ports; 99/100 block-8 skip covers only 2.60 pp |
| 3 | `moe_gemm_ggml` | 8 640 | 19 486.0 | 18.31 % | 2 255 | covered — 89/89b (IQ3_XXS WMMA + IQ2 balance) |
| 4 | `all_reduce` | 6 380 | 13 750.6 | 12.92 % | 2 155 | covered kernel 91/93 (ar_oneshot); collective → engine fusion |
| 5 | `mhc_mix` | 8 640 | 5 649.9 | 5.31 % | 654 | untouched (<10 %) |
| 6 | `attn_sparse_sink` | 4 320 | 5 257.2 | 4.94 % | 1 217 | covered — 79 (sparse sink WMMA) |
| 7 | `mhc_post_collapse_rmsnorm` | 6 056 | 4 869.8 | 4.57 % | 804 | untouched (<10 %) — 90 is the `ar_` fused variant (0.16 %) |
| 8 | `index_topk` | 10 288 | 2 730.1 | 2.56 % | 265 | untouched (<10 %) |
| 9 | `swiglu_clamped` | 8 640 | 1 954.3 | 1.84 % | 226 | untouched (<10 %) |
| 10 | `gemm_nt_f32` | 4 644 | 1 602.7 | 1.51 % | 345 | untouched (<10 %) |

Top-10 sums to **93.56 %**. Beyond top-10: `moe_gather` 1.31 % (1 390.7 ms); `embed_lookup_planes` 1.12 % (1 194.5 ms); `rope_rows_roundtrip` 0.88 % (936.8 ms); `cast` 0.50 % (533.2 ms); `index_candidates` 0.39 % (419.4 ms); `gemm_nt` 0.29 % (310.8 ms); `stream_gate_add` 0.26 % (275.0 ms); `ds41_rope_rows` 0.25 % (265.6 ms); `rmsnorm` 0.21 % (222.5 ms); `mhc_collapse_rmsnorm` 0.17 % (185.7 ms); `rmsnorm_rope_roundtrip` 0.17 % (179.0 ms); `entry_store` 0.16 % (174.2 ms).

Family breakdown of the top ops:
- `index_score` **19.77 %** splits (4-rank): `block=8` (99/100 gather skip) 1 904 calls
  2 772.8 ms = **2.60 %** total @1.46 ms/call; no-block `ratio=1` (width 409 601) 2 096 calls
  7 267.6 ms = **6.83 %** @3.47 ms/call; no-block `ratio=2` (width 204 801) 6 288 calls
  11 000.4 ms = **10.33 %** @1.75 ms/call. → **17.16 pp of its 19.77 % is outside 99/100's
  block-8 path**.
- `gemm_nt_ggml` **21.83 %**: the two M=1 `blk.1.engram_kv.weight` / `blk.14.engram_kv.weight`
  rows (`q6_K` N=25 600 K=6 144) are 2 366.6 + 2 320.4 = **4 687.0 ms = 4.40 %** of P1 total
  (~49 ms/call, 48 calls each over 4 ranks) — ~20 % of the family; the other 642 rows spread the
  remaining 18 548 ms (top `attn_q_b` rows ~166–180 ms over 108 calls each, ~1.6 ms/call).
- `all_reduce` **12.92 %**: 6 380 calls (1 595/rank, 81 buffer instances × ~20 calls), 2 155
  µs/call average (rank 0: 1 861 µs/call). Collective prefix (all_reduce + all_gather 0.15 % +
  ar_mhc_pcn 0.16 %) = **13.23 %**.
- `mhc` family (prefill): `mhc_mix` 5.31 % + `mhc_post_collapse_rmsnorm` 4.57 % +
  `mhc_collapse_rmsnorm` 0.17 % + `mhc_post` 0.15 % + `ar_mhc_post_collapse_rmsnorm` 0.16 % =
  **10.36 %**.

## P2 — decode (spec ON, 48 tok ×3), 4-rank sum 12 291.6 ms (3 072.9 ms/rank)

| # | op | calls (4-rank) | ms (4-rank sum) | share | µs/call | class |
|---:|---|---:|---:|---:|---:|---|
| 1 | `gemm_nt_ggml` | 96 600 | 2 716.6 | 22.10 % | 28 | covered — 87 (dispatch-table M1 rows) |
| 2 | `moe_gemm_ggml` | 24 000 | 2 643.4 | 21.51 % | 110 | covered — 89/89b (IQ3_XXS WMMA + IQ2 balance) |
| 3 | `ar_mhc_post_collapse_rmsnorm` | 11 100 | 1 369.7 | 11.14 % | 123 | covered — 90 (mhc_pcn wide) |
| 4 | `all_reduce` | 15 300 | 1 052.4 | 8.56 % | 69 | covered kernel 91/93 (ar_oneshot); collective → engine fusion |
| 5 | `attn_sparse_sink` | 12 900 | 888.0 | 7.22 % | 69 | covered — 79 (sparse sink WMMA) |
| 6 | `moe_gemm_q` | 1 800 | 619.3 | 5.04 % | 344 | untouched (<10 %) — drafter DSpark MXFP4 MoE |
| 7 | `gemm_nt` | 14 700 | 395.1 | 3.21 % | 27 | untouched (<10 %) — drafter dense (`dspark.fc` 295 ms/4) |
| 8 | `embed_lookup_planes` | 600 | 362.3 | 2.95 % | 604 | untouched (<10 %) |
| 9 | `mhc_mix` | 25 800 | 332.8 | 2.71 % | 13 | untouched (<10 %) |
| 10 | `gemm_nt_f32` | 13 800 | 285.4 | 2.32 % | 21 | untouched (<10 %) |

Top-10 sums to **86.76 %**. Beyond top-10: `logits_gemm_ggml` 1.60 % (197.0 ms); `swiglu_clamped` 1.21 % (149.3 ms); `mhc_post_collapse_rmsnorm` 1.18 % (145.5 ms); `router_scored_topk` 0.99 % (121.4 ms); `rmsnorm_rope_roundtrip` 0.94 % (115.9 ms); `rope_rows_roundtrip` 0.91 % (111.8 ms); `rmsnorm` 0.89 % (108.9 ms); `moe_gather` 0.83 % (101.5 ms); `kv_store` 0.71 % (86.8 ms); `moe_scatter` 0.68 % (83.2 ms).

- `moe_gemm_q` (5.04 %, 619.3 ms, 344 µs/call) is the DSpark drafter's 3-layer MXFP4 MoE
  (`n_expert=32 top_k=3 group=128 dtype=mxfp4a8`); `gemm_nt` 3.21 % is the drafter's dense
  gemms (`dspark.fc` 85.7 ms of 395.1 ms) plus draft block attn; both untouched.
- `ar_mhc_post_collapse_rmsnorm` 11.14 % (90) is an `ar_`-fused (all_reduce + mhc_pcn) kernel;
  standalone `all_reduce` 8.56 % (69 µs/call). Collective prefix (all_reduce + ar_mhc_pcn +
  all_gather 0.06 %) = **19.76 %** of decode.
- `mhc` family decode: 11.14 + `mhc_mix` 2.71 + `mhc_post_collapse_rmsnorm` 1.18 +
  `mhc_collapse_rmsnorm` 0.16 + `mhc_post` 0.09 = **15.28 %**.

## Classification vs covered campaigns; 113 target

| op | P1 130k share | P2 decode share | slice | status |
|---|---:|---:|---|---|
| `gemm_nt_ggml` | 21.83 % | 22.10 % | 87 | covered |
| `moe_gemm_ggml` | 18.31 % | 21.51 % | 89 / 89b | covered |
| `attn_sparse_sink` | 4.94 % | 7.22 % | 79 | covered |
| `ar_mhc_post_collapse_rmsnorm` | 0.16 % | 11.14 % | 90 | covered |
| `all_reduce` | 12.92 % | 8.56 % | 91 / 93 | covered kernel; collective → engine fusion |

**Untouched ≥10 %-share candidates:**
- **P1 only: `index_score` 19.77 %** — the single ≥10 % op that is not one of the five campaign
  ports. Caveat: 99/100 already reworked the indexer (keep + block-8 skip, the `block=8` rows);
  that path is only 2.60 pp of the 19.77 %, so **17.16 pp remains on the no-block `row_part`
  paths** (ratio-1 6.83 % @3.47 ms/call; ratio-2 10.33 % @1.75 ms/call). → **113 should be a
  focused `index_score` kernel campaign at the 130k geometry** (the share grew from 4.9 % at 22k
  in 105's v2.14 map to 19.8 % at 130k as context widens).
- **P2: none ≥10 %.** Best untouched are `moe_gemm_q` 5.04 % (drafter MXFP4 MoE), `gemm_nt`
  3.21 %, `embed_lookup_planes` 2.95 %, `mhc_mix` 2.71 %, `gemm_nt_f32` 2.32 %.
- **Sub-10 % prefill notes:** `mhc_mix` 5.31 % + `mhc_post_collapse_rmsnorm` 4.57 % → the
  prefill mhc family is **10.36 %** combined (a fusion/wide-row candidate rather than one ≥10 %
  op); `gemm_nt_ggml`'s engram_kv M=1 rows (4.40 % of total) are a sub-family to look at inside
  87's list; `moe_gather` 1.31 %, `embed_lookup_planes` 1.12 % at 130k are minor.

**Diffuse collective/sync share (needs engine fusion, not a kernel campaign):** P1 `all_reduce`
**12.92 %** (13 750.6 ms, 6 380 calls, 2 155 µs/call) plus `all_gather` 0.15 % + `ar_mhc_pcn`
0.16 % = **13.23 %** of 130k prefill; P2 standalone `all_reduce` 8.56 % + fused `ar_mhc_pcn`
11.14 % + `all_gather` 0.06 % = **19.76 %** of decode. The ar_oneshot handshake (91/93) already
landed; the remaining collective time is sync/overlap → engine fusion.

**Verdict:** if "untouched" means not in the five Hyperloom campaign ports, the next ≥10 %
kernel target is **`index_score` at 130k prefill (19.77 %) for 113**; if 99/100 counts as
coverage there is **no untouched ≥10 % op left** and 113 must be either engine fusion for the
collective share (12.92 % prefill / 19.76 % decode collective-bearing) or the sub-10 % mhc
family (10.36 % prefill combined) / drafter `moe_gemm_q` (5.04 % decode). No code change, no
gate, no merge.

## Artifacts

`/home/don/llms/models/research/radiance/a-b-112/` — `arm-P1-prof.yaml`, `arm-P2-prof.yaml`,
`probe130k.py`, `decode.py`, `run_all112.sh`, `run_p1_112.sh`, `summarize_ops.py`, `window.log`,
`run.out`, `run_p1.out`, `arm-p112-1.log`, `arm-p112-1-bootfail.log`, `arm-p112-2.log`,
`P1-probe.json`, `P2-probe.json`, `p112-1-{health,arena}.txt`, `p112-2-{health,arena}.txt`,
`ops-p1.{txt,json}`, `ops-p2.{txt,json}`.
