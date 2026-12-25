# 124 — long-ctx real-world profile: why 22k–270k decode reads 0.1–1.1 tok/s

**Result:** the live 0.1–1.1 tok/s is **concurrency, not the single-client long-ctx step**: on a
quiet `:8020` single client the same build decodes **18.2 tok/s at 22k, 16.4 at 30k, 10.2 at
112k** (96 tokens each, step 127 / 145 / 358 ms, tokens/step 2.3 / 2.4 / 3.8), and a 22k decoder
beside a 112k prefill still reads **3.45 tok/s** when its step is short (129 ms). The live daily
(pid 83545, two Hermes turns in flight, 17 154-token decode + 272 877-token prefill) sat at
`engine_steps_held_total 0` with `--prefill-interleave auto` in force: its decode-step EMA was
**2.97 s** (long-ctx multi-seq steps) against ~9 s mixed/pure chunk steps, so auto's
`floor(0.25·chunk/decode)` = 0 (0.75) granted **no decode-only steps** — the decoder rode one
9 s mixed step per token (request 10: +3 output in 5 steps over 45 s = 0.033 tok/s; lifetime
0.094 tok/s). The long-ctx *step* is the **indexer**: the 22k step profile vs the 2 337-token
short step shows the entire +59 ms delta in `index_topk` (43.2 ms, 8 calls) +
`index_candidates` (14.1 ms, 1 call) + `index_score` (0.9 ms); every other family is unchanged
(`moe_gemm_ggml` 16.8→16.7, `attn_sparse_sink` 5.7→5.9, `gemm_nt_ggml` 0.4→2.4). **Fix landed:**
`ds_index_topk` (C > 4096) and `ds_index_candidates` (nw ≤ 2048) now radix-threshold-select in
O(4C)/O(5C) reads instead of the O(K·C) / O(KB·C·block) rank loops — row bench `index_topk` M=6
K=512: **5.18→0.82 ms @24.3k, 39.0→0.68 @131k, 81.4→1.29 @275k** (2–63×);
`index_candidates` M=6 block 8 KB 2048: **15.2→0.32 ms @24.3k, 87.8→0.54 @131k** (47–164×);
bit-exact against the base kernels (topk list diff **0/1024** at 5k/12k/24.3k/25.7k/40k/131k,
72 tie/keep cases 0 failed, 44 candidate cases 0 failed (incl. KB 2049), 30-rep repeat 0), kbench `rec74 --op
index` **10/10 exact 0.000**, main **276/275** (only the pre-existing `rec74 mhc_mix hc=8`
exact mismatch, rel 1.055e-08), 93b 16/16, 97 4/4. Engine before → after (`:8020` only, same
prompts, fresh serve): single 22k **TTFT 24.2→18.4 s, decode step 127.0→70.4 ms**; 30k **29.2→22.8 s,
144.5→72.2 ms**; 112k **200.7→97.9 s, 357.6→80.9 ms, 10.2→45.4 tok/s**; 22k beside 112k: 22k
decode **3.45→7.08 tok/s**, mixed chunk step **6.83→5.00 s**, 112k TTFT **255→138 s**; 4×22k
per-stream decode **2.2/4.7/10.7/20.4 → 4.4/10.0/25.1/31.3 tok/s**. Gate
**`ae4e957bb200bb02` PASS** on `777c1332` (27.4 s) and this report commit's gate
**`44f90c8cb1c06424` PASS** (34.6 s); report `docs/reports/124-longctx-realprofile.md`;
branch `night/124-longctx-realprofile`; no merge.

## Live traffic and log

`~/ai/logs/radiance-mac.log` (daily `:8000`, build `cafdb79e`, requests after 15:18) is Hermes
agents: prompts 17k–272k, 35 tools, up to `max-num-seqs: 4` in flight, clients aborting at 30 s:
22 147 cache 0 → abort 30 s; cache 18 432 → TTFT 8.78 s, 19 tok @0.9 tok/s; cache 22 128 →
TTFT 3.16 s, 30 tok @1.1 tok/s; 300 s → 150 tok @0.5; 30 474 → TTFT 97.4 s, 65 tok in 600 s
@0.1; 112 849 → TTFT 213.5 s, 163 tok @0.7; 254 839–272 885 → 900 s aborts gen 0; 444 tok
prompt → TTFT 29.84 s (queued). The serving instance's startup lines: `--prefill-interleave
auto … up to 0.25 of the chunk step's measured time (at most 64 steps)`, `--busy-prefill-chunk
3072`, `draft policy: block drafter depth 5 … hit_holes_draft yes: a prefix hit ends 129 tokens
before the prompt's end so the drafter's window is recomputed`. The log has **104
`W step: nothing has been logged for 20–40 s`** stall lines (the mixed/chunk steps below).

Two unrelated observations in the tail: (1) the instance that served the 16:40 traffic died at
step 141 with `E kernel ref_ngram_ids (libref, host domain) refused op 'ngram_ids' at M=6 [band
M<=6144] geometry {heads=24 ngram=4 eos=2 M=6144} … shape this kernel does not serve`, stopping
requests 10 (`finish=error gen=58`) and 14 (`gen=0`) at ~16:43:50; (2) every Mac `build-mac`
that relinks the shared `~/ai/src/radiance-mac/build/radiance_home/kernels/libr4d.so` while the
daily starts gives `E plugin … libr4d.so failed to load: symbol not found` and the daily is
restarted by its supervisor (`I stopping: draining in-flight requests`). Neither is this
slice's fix; the first is a live crash worth a follow-up.

## Live counters (passive reads of `:8000/metrics` + `/stats`, 16:40–16:46 CST)

Instance pid 83545, started 15:18, 16 requests served; two in flight when sampled:
- request 10: state decode, prompt 17 154, cached 6 144, computed 17 210, **output 57**, age
  783.7 s, ttft 208.7 s, prefill 203.8 s, lifetime tps **0.094**;
- request 14: state prefill, prompt 272 877, cached 116 736, computed 175 104, age 331 s.

Counters (135→140 steps): `steps_prefill 9`, `steps_mixed 65→70`, `steps_decode 61`,
**`engine_steps_held_total 0`**, `prefill_chunks_capped 34`, `engine_step_seconds_decode_total
181.2 s / 61 = 2.97 s` per pure decode step, `step_ns_decode_best = 0` (no pure decode step ever
had one sequence), `prefill_tokens_total 240 732`, `decode_tokens_total 315`, `draft 550 /
accepted 168` (30.5 %), `draft_reach_declined_steps_total 65`, `decode_rows_unspeculated 37`.
Sampling `/stats` at 16:41:21 → 16:43: over 5 steps (~9 s each, all mixed) request 14 advanced
+9 216 prompt tokens (3 × 3072 chunks = ~338 tok/s) and request 10 advanced **+3 output tokens**
(one per mixed step = 0.033 tok/s).

## Single-client replay on `:8020` (base build, quiet, fresh serve per run)

`probe124.py` (artifacts `~/.hermes/cache/scratch/m124/`, Mac `~/m124/`): `temperature 0`,
thinking off, `max_tokens 96`, prompts built from `~/m117/long24k.txt` (rotated slices, cache 0
every row). `prefill ms` is `timings.prompt_ms` (admit → first token; `ttft ms` adds the ~10 ms
received→admit and, on the first request after boot, ~ms compile), `decode tok/s` is
`timings.predicted_per_second`, `tok/step` and `decode step ms` are the `/metrics` deltas
`decode_tokens_total / steps_decode` and `step_seconds_decode_total / steps_decode`.

| build | prompt | prompt_n | TTFT s | prefill ms | prefill tok/s | decode tok/s | tok/step | decode step ms | draft acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 22k | 22 144 | 24.16 | 24 150 | 917 | **18.24** | 2.34 | 127.0 | 55/205 |
| base | 30k | 30 464 | 29.22 | 29 212 | 1 043 | **16.44** | 2.40 | 144.5 | 56/200 |
| base | 112k | 112 822 | 200.73 | 200 722 | 562 | **10.23** | 3.77 | 357.6 | 72/130 |
| fix | 22k | 22 144 | 18.36 | 18 357 | 1 206 | **32.13** | 2.26 | **70.4** | 53/210 |
| fix | 30k | 30 464 | 22.79 | 22 787 | 1 337 | **31.37** | 2.31 | **72.2** | 55/210 |
| fix | 112k | 112 822 | 97.94 | 97 933 | 1 152 | **45.36** | 3.81 | **80.9** | 73/130 |

A repeat of the fixed build (same prompts, fresh serve) reads prefill 18 476 / 22 755 / 98 234 ms
and decode step 71.4 / 70.4 / 81.1 ms — prefill and step are stable (±1 %); decode **tok/s**
moves with draft acceptance (36.0 / 52.0 / 43.6 tok/s this run, 2.6 / 3.7 / 3.6 tok/step).
Greedy continuations drift across boots on this model (the `doc` drift of 112/117/118; the same
fixed build produced two different 22k heads and the base build a third), so content is not an
exactness oracle — the kernel row benches are (below).

## Step op-profile at 22k vs the short step (`profile-ops`, `RADIANCE_PROFILE_EVERY=1`)

One serve with `profile-ops: true` on `:8020` (short `doc_prompt.txt`, 2 337 tokens, then the
22k prompt; `max_tokens 12`). Per-op dump deltas, device event sums, one clean decode step
(dump 13 − 12 at 22k; dump 2 − 1 at short); profile timings are inflated and some rows carry
timestamp artifacts (112's caveat), so the shares are the signal:

| family | short decode ms/step | 22k decode ms/step | 22k calls/step |
|---|---:|---:|---:|
| **`index_topk`** | 0.20 | **43.15** | 8 |
| `moe_gemm_ggml` | 16.80 | 16.70 | 80 |
| **`index_candidates`** | 0.47 | **14.10** | 1 |
| `attn_sparse_sink` | 5.69 | 5.87 | 43 |
| `embed_lookup_planes` (host) | 5.07 | 3.81 | 2 |
| `gemm_nt_ggml` | 0.41 | 2.42 | 562 |
| `logits_gemm_ggml` | 1.96 | 1.96 | 2 |
| `moe_gemm_q` | 1.56 | 1.55 | 6 |
| **`index_score`** | ~0 | **0.91** | 8 |
| `moe_scatter_inv` | 0.60 | 0.63 | 40 |
| `mhc_post_collapse_rmsnorm` | 0.54 | 0.49 | 81 |
| `gemm_nt_f32` | 0.23 | 0.21 | 46 |
| **sum of families** | **20.6** | **79.8** | |

The indexer (topk + candidates + score) is **58.2 ms of the 79.8 ms device sum** at 22k decode
and ~0 at 2 337 — the entire long-ctx delta; the real base decode step from `/metrics` is
127.0 ms, and the fixed build's 70.4 ms matches 127 − 58 ≈ 69.

Prefill chunk at the same 22k prompt (6 144-token chunk step, mean of 3 deltas, device sum
5 482 ms): `moe_gemm_ggml` 1 260, `gemm_nt_ggml` 1 082, **`index_topk` 874**,
`attn_sparse_sink` 807, **`index_candidates` 381**, `index_score` 275, `gemm_nt` 185,
`gemm_nt_f32` 184, `mhc_mix` 118, `embed_lookup_ggml` 116. The same two indexer kernels are
≈23 % of a 22k chunk step and grow linearly with the prompt's live width (the 112k prefill
200.7 s against 917 tok/s at 22k).

## Concurrency vs long-ctx step — verdict: concurrency

**It is concurrency — but the long-ctx step is the indexer that makes the scheduler's
concurrency policy collapse.** Evidence:

| run (base build, `:8020` quiet) | TTFT s | prefill tok/s | decode tok/s | decode step ms | steps p/mix/dec |
|---|---:|---:|---:|---:|---|
| 22k alone | 24.16 | 917 | 18.24 | 127.0 | 6/0/41 |
| 22k **beside a 112k prefill** | 70.60 | 330 | **3.45** | 129.2 | 10/5/46 |
| 112k in that pair | 255.22 | 442 | 7.88 | — | 22/5/57 |
| 4×22k concurrent (per stream, 0..3) | 53.0–118.3 | 416/221/204/192 | **2.23 / 4.72 / 10.68 / 20.44** | 130–157 | 8–11 / 3–7 / 28–85 |

- A 22k decoder beside a 112k prefill keeps its step at 129 ms and gets **46 decode-only (held)
  steps** + 5 mixed steps: `:8020/stats` sampled during the run shows `steps 39, pf/mix/dec
  10/3/26, steps_held 26` and 18 s later `held 46`. Auto prefill-interleave gave n ≈ 9 here
  (0.25 × ~5 s chunk / 0.13 s step). Decode is 5.3× slower than alone only because it shares
  the GPU with the prefill (the p/m/d split and the chunk steps).
- The four concurrent 22k scans spread 2.2→20.4 tok/s by how long each one's decode overlapped
  other requests' prefills; the last one (no prefills left) reads 20.4 ≈ the 18.2 alone.
- In the live daily the decode step is **2.97 s** (2–4 sequences at 112k–272k) and a
  mixed chunk step ~9 s (two 3072-token chunks at long ctx + decode rows). Auto's n =
  `floor(0.25 × ema_chunk / ema_decode)` = `floor(0.25 × 9 / 2.97)` = `floor(0.76)` = **0**:
  no held steps (`engine_steps_held_total 0`), so the decoder advances one token per 9 s mixed
  step. With `max-num-seqs 4` the long prefills stay in flight for minutes (272k TTFT 200–250 s
  alone), which is why the live rates sit at 0.1–1.1 tok/s and not 3–18.

## Fix — radix-threshold selection in the two indexer kernels (`libr4d/r4d_ds41_attn.metal`)

- `ds_index_topk`, `C > 4096` and `min(K,C) ≤ 2048` (the production K=512 case): replaced the
  K-pass rank loop (each pass scanned all C positions; `O(K·C)` reads per row = 39/82 ms at
  131k/275k) with 4 byte passes of a 256-bin threadgroup histogram over `ds_key(v)` to find the
  K-th key T, then taking keys > T and the **lowest `rem` positions among key == T** (contiguous
  256-thread slices keep position order), one ascending bitonic sort of the ≤ 2048 chosen
  positions, store. Same (key desc, position asc) selection, same -1 tail, same ascending list.
  The score plane is no longer marked `-inf` (it is allowed to be: `index_topk` is its last
  reader, schema "may overwrite"); the `min(K,C) > 2048` pass-per-rank fallback and its -inf
  marks are unchanged.
- `ds_index_candidates`, `nw ≤ 2048`: same radix over the **block keys** (block max, pin block
  `+inf`), taking keys > T and the lowest block indices among key == T, building the keep
  bitmap from a `selb[2048]` list (`taken` zeroed first, bits ORed by thread 0). O(5C) score
  reads vs KB·block·nb = 2048·C. The `nw > 2048 || a->KB > 2048` single-thread fallback is
  unchanged (review fix: `selb` holds at most `min(KB, nb)` block ids, so a legal
  `topk_blocks > 2048` — e.g. width 16 392, block 8 → nb 2049, nw 65, KB 2049 — takes the
  old rank loop instead of writing past `selb[2048]`).
- One `#include <metal_atomic>`; `hist[256]` 1 KiB added to each kernel's threadgroup memory.

Row bench on the Mac (`bench_topk`, `cand_test`, M=6, warm medians; base vs new kernel on the
same inputs):

| `index_topk` ctx (K=512, live width 409 601) | base ms | new ms | speedup |
|---:|---:|---:|---:|
| 5 000 | 1.347 | 0.770 | 1.7× |
| 24 303 | 5.180 | 0.824 | 6.3× |
| 65 536 | 17.627 | 0.410 | 43× |
| 131 072 | 39.001 | 0.679 | 57× |
| 275 289 | 81.423 | 1.285 | 63× |

| `index_candidates` (block 8, KB 2048) | base ms | new ms | speedup |
|---:|---:|---:|---:|
| C=24 303 | 15.223 | 0.323 | 47× |
| C=131 072 | 87.804 | 0.536 | 164× |

Exactness (oracle = the shipped base kernel, and the repo's libref kbench rows):
- `topk_test`: 6 widths (5 000/12 000/24 303/25 678/40 000/131 072), K=512, M=2, full reach:
  **diff 0/1024** every width (also 0 at half reach).
- `topk_ties`: 72 cases (6 widths × K 64/512/1024 × 4 modes: uniform, small-int ties,
  repeated value, has_keep + -inf holes at 3 %/98 %), **0 failed**; 30 repeats of the new
  kernel on one input: **diff 0/1024**.
- `cand_test`: 44 cases (C 5k/24.3k/25.7k/40k/131k × ratio 1/2 × full/half reach × holes,
  block 8, KB 2048, plus the review case KB 2049 at C 5 000 (nb 625 < KB) and C 16 392
  (nb 2049, nw 65) modes 0/1 → old rank loop vs new fallback, bits 1250/1250 and 4098/4098
  both rows), **0 failed**; 30 repeats: **diff 0/314**.
- kbench on the built tree (`~/m124/kb/`): `rec74 --op index` **10/10 exact, worst 0.000**;
  the five fixtures **276 checked, 275 passed, 1 failed** — the pre-existing `rec74 mhc_mix
  M=2 n=4 hc=8` exact mismatch (rel 1.055e-08, same as 117/112), 236 capped, 8 vacuous;
  `rec93b_prefill` 16/16 (7.390e-03), `rec97_nax_i8` 4/4 (7.390e-03).

Engine before → after (same probe, `:8020` quiet, fresh serve; `tok/s` varies with acceptance,
the bold **step ms** and prefill ms are the hardware deltas):

| prompt | prefill ms base → fix | decode step ms base → fix | decode tok/s base → fix |
|---|---:|---:|---:|
| 22k | 24 150 → **18 357** (−24 %) | 127.0 → **70.4** (−45 %) | 18.24 → 32.13 |
| 30k | 29 212 → **22 787** (−22 %) | 144.5 → **72.2** (−50 %) | 16.44 → 31.37 |
| 112k | 200 722 → **97 933** (−51 %) | 357.6 → **80.9** (−77 %) | 10.23 → 45.36 |
| 22k beside 112k | 22k prefill 66 835 → 50 177 (330→440 tok/s) | 22k step 129.2 → **71.0** | 22k 3.45 → **7.08**; 112k 7.88 → **29.81** |
| 22k beside 112k | 112k TTFT 255.2 → **137.6** s (prefill 442→820 tok/s) | mixed chunk step 6 830 → **4 999** ms | — |
| 4×22k per stream | TTFT 53/105/113/118 → 46/83/89/92 s | — | 2.23/4.72/10.68/20.44 → **4.41/9.97/25.11/31.34** |

The fix also makes the scheduler's auto interleave recover on the live shape: the 22k decoder
beside 112k gets 44 decode-only steps + 4 mixed (base 46 + 5 with 129 ms steps), and the
decode-step EMA that floored n to 0 on the daily is cut ~4× at 112k.

## Recommendation / follow-ups (not landed)

- `index_score` is now the only linear-in-ctx indexer term (8 calls, 0.9 ms at 22k, ~10 ms at
  112k prefill rows still grid.y = 1 — 117's open item). The fixed 112k step (80.9 ms) is still
  10.5 ms above 22k (70.4), consistent with `index_score` + indexer width scaling.
- Scheduler policy: `--prefill-interleave auto` floors to 0 whenever a decode step costs more
  than a quarter of a chunk step (here because 2–4 long-ctx sequences make a decode step 3 s
  against a 9 s chunk). With the indexer fixed the step is 70–81 ms and n is ~12–30, but a
  `max(1, n)` floor when a decoder is waiting (or `prefill-interleave: auto:1` on the daily)
  would keep a decoder from ever riding every chunk step. Not changed here: policy A/B should
  be measured on the fixed build.
- `--busy-prefill-chunk 3072` is half the 6 144-token chunk: a shared step carries ≤ 3072 tokens
  per prefill (two prefills fill 6 144), which is what puts 2 prefills into one 9 s mixed step.
  Left as is (now ~4–5 s with the indexer fixed).
- Live crash follow-up: libref `ngram_ids` refuses `M=6` on `geometry {heads=24 ngram=4 eos=2
  M=6144}` and stops the daily when a tools request decodes past its draft rows; see the log
  lines above.
- `deploy/mac/mac-daily.yaml` unchanged (api-key-env stays commented).

## Gate / artifacts

- Code + report gate **`c5b461f41e15458d` PASS** on `0b22dcae` (92.5 s: build-host 38.1 s / 202
  tests green, build-mac 54.3 s, smoke-mac 0.1 s `radiance-on-mac-ok`); docs-tip gate
  **`7822f846169aa462` PASS** on `0a28eb69` (27.2 s). The first gate on this worktree failed
  exactly `text_test / quant_test / recipe_test` in build-host under `CCACHE_BASEDIR` (`__FILE__`
  made relative in ccache hits): deleted those 4 test objects and rebuilt with `CCACHE_DISABLE=1`,
  re-gated — no repo change (harness note). Rebased onto `mac/metal` `75192474` (121–123 merged)
  before gating.
- Review fix (reject → this commit): `ds_index_candidates` one-thread fallback now covers
  `a->KB > 2048` as well as `nw > 2048` (was an OOB `selb[2048]` write for a legal
  `topk_blocks > 2048`, e.g. C 16 392 block 8); `cand_test` gains the KB 2049 cases; short-step
  `index_topk` corrected to 0.20 ms (delta 1→2 in `prof124.log`; table total 20.6 stays).
  Review-fix gate **`d5d38d45f604385e` PASS** on `b581be7e` (30.9 s: build-host 23.1 s,
  build-mac 7.6 s, smoke-mac 0.1 s); docs-tip gate **`ea7d9b1a38e307d5` PASS** on `52681d26` (27.8 s); the next docs tip
  `018d3bdd` gate **`2dec354b0de2f054` PASS** (29.8 s; one earlier gate on that same tip
  failed only the host `device_test`, 1/202, and passed on immediate re-gate — not this
  diff), `777c1332` gate **`ae4e957bb200bb02` PASS**; this report commit's gate
  **`44f90c8cb1c06424` PASS** (34.6 s: build-host 26.8 s, build-mac 7.7 s, smoke-mac 0.1 s).
  Branch `night/124-longctx-realprofile`; no merge.
- Worktree `night/124-longctx-realprofile`; base `cafdb79e`; code change
  `libr4d/r4d_ds41_attn.metal` (+ docs/report, task Result, MEMORY); no merge.
- Artifacts host `~/.hermes/cache/scratch/m124/`: `probe124.py`, `parse_profile.py`,
  `probe_single.out`, `probe_conc.out`, `probe_sfixA.out`, `probe_sfixB.out`,
  `probe_conc_fix.out`, `single.json`, `single_fix.json`, `single_fixA.json`, `single_fixB.json`,
  `conc.json`, `conc_fix.json`, `prof124.log`, `prof_parsed.txt`, `prof_summary.json`,
  `kfix/attn_new.metal`, `bench_topk.mm`, `topk_test.mm`, `topk_ties.mm`, `cand_test.mm`,
  `daily_log_tail.txt`; Mac `~/m124/` (`snap/`, `cfgs/base.yaml`, `kb/`).
- `:8020` killed after every run; `:8000` daily left running (the test serves used the `~/m124`
  snapshot); TF parked; AMD `:8010` untouched.
