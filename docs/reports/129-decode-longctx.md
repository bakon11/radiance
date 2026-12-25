# 129 — decode at long context: profile the growing family, split `index_score`'s grid.y

**Result:** on a quiet `:8020` (daily config `deploy/mac/mac-daily.yaml`, `profile-ops: true`,
`RADIANCE_PROFILE_EVERY=1`, `max_tokens 8`, shared-prefix prompts at 22 081 / 64 081 / 130 099
tokens) the decode step is **55.4 / 59.6 / 67.4 ms** (profiled serve, spec ON) and
**46.9 / 48.9 / 55.0 ms** (spec OFF) — and the one family that grows is the **indexer**:
`index_score` **7.21 ms/step (0.902 ms/call × 8 = 10.7 % of the step)** at 130k vs 0.90 ms
(0.112 × 8 = 1.6 %) at 22k (spec ON; spec OFF 7.49 ms = 13.6 %), plus `index_topk` 3.70 ms
(0.462 × 8 = 5.5 %) and `index_candidates` 0.41 ms (0.415 × 1 = 0.6 %): the indexer is **16.8 %
of the 130k step (spec ON) / 21.3 % (spec OFF)** against 3.3 % / 4.5 % at 22k. Every other family
is flat in ctx (`moe_gemm_ggml_gated` 7.28 → 7.76, `gemm_nt_ggml` 4.77 → 4.78, `attn_sparse_sink`
2.94 → 3.13, `moe_gemm_ggml` 3.67 → 4.19, `logits`/`mhc_mix`/`moe_gemm_q` within ±2 %). Spec depth
does **not** multiply the indexer: spec-ON verify rows (M=4) and spec-OFF plain rows (M=1) cost
the same per `index_score`/`index_topk` call at 130k (profile 11.33 vs 11.74 ms/step; row bench
M=4 1.407 vs M=1 1.431 ms/call at parts=8). **Landed lever (one slice):** `libr4d/r4d_ds41_attn_metal.mm`
`index_score_m` raised the grid.y parts cap **8 → 128** (plus `parts <= sc->shape[1]/64` so short
ctx keeps ≥64 columns a part; `RADIANCE_INDEX_SCORE_SPLIT=N` caps it — **`=8` is the rollback and
the A/B arm**). The kernel is unchanged and the score is bit-equal (every column one part; 0
differing floats over ~2.15e9 comparisons, `rec74 --op index` 10/10 exact on both arms). Row
bench: `index_score` **1.431 → 0.252 ms/call at 130k M=1 (5.7×)**, **1.407 → 0.499 at M=4
(2.8×)**, 2.594 → 0.339 at 245k M=1 (7.7×), 2.545 → 0.785 at 245k M=4 (3.2×); M=256 prefill
unchanged (parts stays 8). Quiet engine A/B (same binary, spec ON) — profiled serve real step
55.4 → 55.0 / 59.6 → 56.6 / 67.4 → **61.9 ms** at 22k/64k/130k; **unprofiled** probe 46.2 → 43.8
/ 53.7 → 51.2 / 62.4 → **55.0 ms (−4.7 to −11.9 %)**; spec-OFF control (profiled) 46.9 → 44.6 /
48.9 → 45.7 / 55.0 → **48.6 ms (−4.9/−6.5/−11.6 %)**. At 245k single-client the step is **52–58 ms**
(not 8.9 s): the live `:8000` 8.90 s `decode_step_seconds_recent` is not reproduced by ctx alone.
Report `docs/reports/129-decode-longctx.md`; code gate `06878538f1fab7d9` PASS; fork
`night/129-decode-longctx`; no merge.

## 1. Method

- Fresh `:8020` serve per arm from `~/ai/src/radiance-mac` (build of this branch; `:8000` daily
  pid 85345 untouched; `:8020` killed after every arm). Config = `deploy/mac/mac-daily.yaml` with
  `port: 8020`; profile arms add `profile-ops: true` and env `RADIANCE_PROFILE_EVERY=1`; spec-OFF
  arms set `num-speculative-tokens: 0`, `draft-hybrid: off`, `draft-depth: fixed`.
- Prompts: one shared prefix from `~/m117/long24k.txt` repeated, cut to ~22k / ~64k / ~130k tokens
  plus the same "Continue the technical notes…" suffix (`~/m129/prompts/p22k|p64k|p130k.txt`).
  `temperature 0`, `enable_thinking: false`, `max_tokens 8`. Request 1 has `cache 0`; request 2
  hits `cache 22048` (prompt 64 081); request 3 hits `cache 64048` (prompt 130 099) — every row
  reports its real `prompt_n`/`cache_n`/`predicted_n`.
- The Mac was busy with the live daily for the first two serves (baseline spec-ON and spec-OFF
  pre-lever runs at 11:06–11:16 UTC); Bakon paused `:8000` traffic mid-slice and all tables below
  are from the **quiet** re-runs (17:28–17:45 UTC): `~/m129/prof_on8q.log`,
  `prof_on128q.log`, `prof_off8q.log`, `prof_off128q.log` (host
  `~/.hermes/cache/scratch/m129/`). The quiet pre-lever arm (`*8q`, `RADIANCE_INDEX_SCORE_SPLIT=8`)
  is behaviorally identical to the base tree and is the "before" profile; `*128q` is the landed
  lever.
- Blocks: `RADIANCE_PROFILE_EVERY=1` dumps cumulative per-op tables every step; step = delta from
  the previous dump. Request 1's block 0 merges the first two steps, and each request's **6 full
  verify steps** (index calls 8, logits 2, `moe_gemm_q` 6; spec OFF: logits 1, `gated` 40) are
  averaged; the 7th (last-token) step has no indexer and is excluded. Positive-row ms are summed
  (negative-duration rows are `GPUEndTime` artifacts, 91c §e). Profiled steps are slower than
  unprofiled ones; the "share" column uses the profiled serve's own `/metrics`
  `engine_step_seconds_decode_total / engine_steps_decode_total` step (`55.4 / 59.6 / 67.4 ms`
  spec ON, `46.9 / 48.9 / 55.0 ms` spec OFF) so row vs step is apples-to-apples.

## 2. Family table, spec ON (daily config, pre-lever = `RADIANCE_INDEX_SCORE_SPLIT=8`)

Cell = **ms/step**; parenthesis = ms/call × calls/step; % = share of the measured step
(55.4 / 59.6 / 67.4 ms). Profile positive-row sum is 54.3 / 57.6 / 62.6 % of the step; the rest
is launch/sync gaps outside any row (96's 8.2 µs/launch + syncs).

| family | 22 081 tok | 64 081 tok | 130 099 tok |
|---|---:|---:|---:|
| `moe_gemm_ggml_gated` | 7.28 (0.182×40) 13.1 % | 7.51 (0.188×40) 12.6 % | 7.76 (0.194×40) 11.5 % |
| **`index_score`** | **0.90 (0.112×8) 1.6 %** | **3.33 (0.416×8) 5.6 %** | **7.21 (0.902×8) 10.7 %** |
| `gemm_nt_ggml` | 4.77 (0.029×162) 8.6 % | 4.75 (0.029×162) 8.0 % | 4.78 (0.029×162) 7.1 % |
| `moe_gemm_ggml` | 3.67 (0.092×40) 6.6 % | 3.83 (0.096×40) 6.4 % | 4.19 (0.105×40) 6.2 % |
| `embed_lookup_planes` (host) | 2.56 (1.281×2) 4.6 % | 2.81 (1.405×2) 4.7 % | 4.06 (2.028×2) 6.0 % |
| **`index_topk`** | **0.74 (0.093×8) 1.3 %** | **1.85 (0.231×8) 3.1 %** | **3.70 (0.462×8) 5.5 %** |
| `attn_sparse_sink` | 2.94 (0.068×43) 5.3 % | 2.98 (0.069×43) 5.0 % | 3.13 (0.073×43) 4.6 % |
| `logits_gemm_ggml` | 1.69 (0.845×2) 3.0 % | 1.69 (0.844×2) 2.8 % | 1.69 (0.846×2) 2.5 % |
| `mhc_mix` | 1.71 (0.020×86) 3.1 % | 1.69 (0.020×86) 2.8 % | 1.59 (0.019×86) 2.4 % |
| `moe_gemm_q` (DSpark) | 1.56 (0.260×6) 2.8 % | 1.57 (0.261×6) 2.6 % | 1.56 (0.261×6) 2.3 % |
| `mhc_post_collapse_rmsnorm` | 0.75 (0.009×81) 1.4 % | 0.73 (0.009×81) 1.2 % | 0.79 (0.010×81) 1.2 % |
| **`index_candidates`** | **0.17 (0.174×1) 0.3 %** | **0.26 (0.259×1) 0.4 %** | **0.41 (0.415×1) 0.6 %** |
| `moe_scatter_inv` | 0.37 (0.009×40) 0.7 % | 0.37 (0.009×40) 0.6 % | 0.39 (0.010×40) 0.6 % |
| `row_topk` | 0.31 (0.310×1) 0.6 % | 0.31 (0.307×1) 0.5 % | 0.31 (0.307×1) 0.5 % |
| `stream_gate_add` | 0.30 (0.152×2) 0.5 % | 0.30 (0.152×2) 0.5 % | 0.30 (0.152×2) 0.5 % |
| `embed_lookup_ggml` | 0.12 (0.062×2) 0.2 % | 0.13 (0.063×2) 0.2 % | 0.11 (0.057×2) 0.2 % |
| **indexer subtotal** | **1.81 ms 3.3 %** | **5.44 ms 9.1 %** | **11.33 ms 16.8 %** |

## 3. Family table, spec OFF (control, pre-lever)

Measured step 46.9 / 48.9 / 55.0 ms; positive-row sum 28.0 / 35.6 / 42.8 % of the step.

| family | 22 081 tok | 64 081 tok | 130 099 tok |
|---|---:|---:|---:|
| **`index_score`** | **1.18 (0.147×8) 2.5 %** | **3.49 (0.436×8) 7.1 %** | **7.49 (0.936×8) 13.6 %** |
| **`index_topk`** | **0.74 (0.092×8) 1.6 %** | **1.87 (0.234×8) 3.8 %** | **3.84 (0.480×8) 7.0 %** |
| `attn_sparse_sink` | 2.95 (0.074×40) 6.3 % | 2.73 (0.068×40) 5.6 % | 2.76 (0.069×40) 5.0 % |
| `mhc_mix` | 2.59 (0.032×80) 5.5 % | 2.77 (0.035×80) 5.7 % | 2.68 (0.034×80) 4.9 % |
| `moe_gemm_ggml_gated` | 2.26 (0.056×40) 4.8 % | 2.39 (0.060×40) 4.9 % | 2.43 (0.061×40) 4.4 % |
| `embed_lookup_planes` (host) | 1.06 (0.528×2) 2.3 % | 0.87 (0.436×2) 1.8 % | 0.98 (0.492×2) 1.8 % |
| `moe_gemm_ggml` | 0.71 (0.018×40) 1.5 % | 0.81 (0.020×40) 1.7 % | 0.95 (0.024×40) 1.7 % |
| `logits_gemm_ggml` | 0.71 (0.711×1) 1.5 % | 0.71 (0.715×1) 1.5 % | 0.71 (0.714×1) 1.3 % |
| `gemm_nt_ggml` | 0.08 (0.000×562) 0.2 % | 0.70 (0.001×562) 1.4 % | 0.48 (0.001×562) 0.9 % |
| `index_candidates` | 0.17 (0.173×1) 0.4 % | 0.26 (0.264×1) 0.5 % | 0.41 (0.410×1) 0.7 % |
| `stream_gate_add` | 0.31 (0.156×2) 0.7 % | 0.33 (0.167×2) 0.7 % | 0.33 (0.165×2) 0.6 % |
| **indexer subtotal** | **2.09 ms 4.5 %** | **5.62 ms 11.5 %** | **11.74 ms 21.3 %** |

Read: every indexer term is linear in ctx (2.9×/3.5×/2.5× and 5.2×/4.1× from 22k to 130k);
everything else holds its ms/call within ±10 % (`mhc_mix` 0.020 → 0.019, `attn_sparse_sink` 0.068
→ 0.073, `gemm_nt_ggml` 0.029 → 0.029, `moe_gemm_ggml_gated` 0.182 → 0.194). `embed_lookup_planes`
is a host-clock row (page faults/link reads, 91c/96): 2.6 → 4.1 ms in spec ON but 1.06 → 0.98 in
spec OFF, so it is noise, not a ctx scalar. `token_map` was quiet in all these runs (≤0.03 ms).

## 4. Spec depth / `engine_steps_ahead_total` question

- A spec-ON verify step carries **1 target + 3 drafts = 4 rows** (`draft-depth: adaptive`,
  `draft-depth-lawless: 3`; profile `moe_gemm_q` 6 calls + `row_topk` 1 + `logits` 2; 7 drafts
  rounds × 3 = 21 drafts in these probes, accepted 0 on this repetitive text). A spec-OFF plain
  step is 1 row (`gated` 40 + `moe` 40, `gemm_nt_ggml` 562, no `moe_gemm_q`).
- Per **call**, the indexer is not multiplied by the 4 rows: `index_score` 130k row bench p8
  M=1 1.431 vs M=4 1.407 ms (the grid is `(M, parts)` and each TG sweeps its own C/parts slice;
  M=1/4/6 all sit far below 80 TGs at p8), and in engine the indexer subtotal at 130k is 11.33
  ms spec ON vs 11.74 ms spec OFF. What speculation multiplies is the rest of the step: verify
  M=4 vs plain M=1 makes the profile sum 42.19 vs 23.55 ms at 130k (+11.1 ms profiled step,
  67.4 vs 55.0 ms) — worth it at ≥2 tok/step, a loss at this probe's 0 accepted. `ahead` steps
  were 4 per spec-ON request and 7 per spec-OFF request (one per decode step), not a multiplier.
- Long point past the task's 130k: one unprofiled `:8020` spec-ON run at **244 970 tok**
  (cache 0 prefill 194.0 s, 1263 tok/s): 3 verify steps **58.3 ms/step**, 2.67 tok/step
  (draft 5 accepted of 9), then the identical prompt again (`cache 244944`, prompt_n 26):
  7 plain steps **51.9 ms/step**. No cliff at 220–248k — the live daily's 8.90 s
  `decode_step_seconds_recent` (pid 85345, 2 sessions in flight at 220–248k, `steps_decode`
  317 at 4.62 s avg) is therefore not single-client ctx scaling; it is concurrency/ahead-step
  waiting or the live request's tool-grammar/sampling shape, not the decode graph measured here.

## 5. Lever — `index_score` grid.y cap 8 → 128 (`RADIANCE_INDEX_SCORE_SPLIT`)

- `libr4d/r4d_ds41_attn_metal.mm`: `index_score_parts_cap()` (env `RADIANCE_INDEX_SCORE_SPLIT`,
  default 128, clamped 1..128, read once) + `parts = min(2048/M, cap, sc->shape[1]/64)`,
  clamped ≥1. Before: `parts = min(2048/M, 8)` — for decode M=1..4 that is 8 threadgroups on an
  80-core M5 Ultra (each row's reach split 8 ways), while prefill M=256 already used
  2048 threads (M=256 × 8 = the same 2048 total grid the new formula preserves for M≥16).
- Kernel unchanged (`ds_index_score` already writes every column from exactly one part and the
  `-inf` tail only at `row.y == 0`). No ABI change, no new kernel/op/fixture.

### Row bench (`~/m129/bench129`, `bench129b`; 15-rep median, warm buffers, `wscale` 1/64, lf8)

| shape | parts 8 (old) | parts 128 (new) | speedup | other parts |
|---|---:|---:|---:|---|
| M=1, 22 147 | 0.375 | **0.171** | 2.2× | p64 0.188 |
| M=1, 130 099 | 1.431 | **0.252** | 5.7× | p64 0.346 |
| M=1, 245 000 | 2.594 | **0.339** | 7.7× | p64 0.512 |
| M=4, 22 147 | 0.371 | **0.215** | 1.7× | p40 0.257 |
| M=4, 130 099 | 1.407 | **0.499** | 2.8× | p40 0.488 |
| M=4, 245 000 | 2.545 | **0.785** | 3.2× | p40 0.786 |
| M=6, 130 099 | 1.422 | **0.620** | 2.3× | p40 0.616 |
| M=6, 245 000 | 3.139 | **1.021** | 3.1× | p40 1.050 |
| M=16, 130 099 | 1.692 | **1.290** | 1.3× | p8 1.692 |
| M=256 prefill, 22 147 (unchanged p8) | 3.184 | (p8) | — | p24 3.123 |
| M=256 prefill, 130 099 (unchanged p8) | 17.860 | (p8) | — | p16 17.658 |
| M=256 prefill, 245 000 (unchanged p8) | 33.577 | (p8) | — | p16 33.015 |

(Full sweeps: `~/m129/bench129.log`, `bench129b.log`; host `~/.hermes/cache/scratch/m129/mac/`.)
At 2 337 ctx parts >8 is flat for M≤16 (0.255–0.279 ms/call vs p8 0.272–0.279; M=16 p128 0.333
vs p8 0.271, which the `C/64` gate avoids: `parts = 2337/64 = 36`, bench p40 0.266). Exactness:
**0 differing floats** vs parts=1 across M 1/4/6/256 × ctx 22 147/64 150/130 099/245 000 × parts
2..128 (bench129) and vs parts=8 across M 1/4/6/16/256 × ctx 2 337/22 147/130 099/245 000 × parts
16..128 (bench129b) — ~2.15e9 float comparisons, 0 diff, no `!diff` marks in either log.

### kbench (Mac build of the branch, `~/m129/kb129.log`)

- Main five fixtures: `rows_ggml` **22/22** (worst 1.824e-06), `rec78` **40/40** (4.418e-05),
  `rec91c_attn_m3` **56/56** (1.635e-04, 4 vacuous), `rec91c_attn` **144/144** (4.236e-04, 4
  vacuous), `rec74` **30 checked / 29 passed / 1 failed** — the pre-existing `rec74`
  `mhc_mix M=2 n=4 hc=8` libref exact mismatch (rel 1.055e-08, same as 99/102/112/117/121/124/128),
  worst 2.523e-03.
- `rec74 --op index`: **10/10 exact, 0.000e+00** on **both** default (split 128) and
  `RADIANCE_INDEX_SCORE_SPLIT=8`.
- `rec93b_prefill` 16/16 (7.390e-03), `rec97_nax_i8` 4/4 (7.390e-03), `rec113_dec256` 8/8
  (1.652e-05), `rec116_slots` 8/8 (7.785e-05).

### Engine A/B (same binary, `RADIANCE_INDEX_SCORE_SPLIT` 8 vs 128, quiet Mac, `:8020` only)

Prompts as §1; `max_tokens 8`, `temperature 0`. Step ms from `/metrics`
`engine_step_seconds_decode_total / engine_steps_decode_total`; `tok/step` from
`decode_tokens_total / steps`.

**Profile-ops, spec ON** (index_score family / positive-row sum / measured step):

| point | index_score ms/step old → new | positive sum ms/step old → new | measured step old → new | Δ step |
|---|---:|---:|---:|---:|
| 22 081 | 0.90 → <0.1 (row artifact) | 30.07 → 29.04 | 55.4 → 55.0 | −0.4 ms (−0.7 %) |
| 64 081 | 3.33 → 0.62 | 34.31 → 30.77 | 59.6 → 56.6 | −3.0 ms (−5.0 %) |
| 130 099 | 7.21 → 1.77 | 42.19 → 35.49 | 67.4 → **61.9** | **−5.5 ms (−8.2 %)** |

**Unprofiled, spec ON** (same prompts, fresh serves, spec-ON draft acceptance 4/12, 2/18, 0/21 old
and 4/12, 2/18, 2/15 new — the coupled drafter is stochastic, so content/acceptance can differ):

| point | step old → new | Δ | tok/step old / new | predicted_ms old → new |
|---|---:|---:|---:|---:|
| 22 081 | 46.2 → 43.8 | −2.4 ms (−5.2 %) | 2.00 / 2.00 | 183.7 → 173.8 |
| 64 081 | 53.7 → 51.2 | −2.5 ms (−4.7 %) | 1.33 / 1.33 | 318.8 → 304.0 |
| 130 099 | 62.4 → **55.0** | **−7.4 ms (−11.9 %)** | 1.00 / 1.40 (steps 7 vs 5) | 431.4 → 270.0 |

**Profile-ops, spec OFF control** (positive sum / measured step):

| point | positive sum old → new | measured step old → new | Δ step |
|---|---:|---:|---:|
| 22 081 | 13.12 → 11.09 | 46.9 → 44.6 | −2.3 ms (−4.9 %) |
| 64 081 | 17.42 → 14.14 | 48.9 → 45.7 | −3.2 ms (−6.5 %) |
| 130 099 | 23.55 → 15.96 | 55.0 → **48.6** | **−6.4 ms (−11.6 %)** |

At 128 parts the `index_score` rows are below the profile timer's resolution (negative
`GPUEndTime` deltas: the 0.1–0.4 ms/step rows above; 91c §e), so the engine claim rests on the
step deltas and the row bench, not the post-lever profile row. Prefill `prompt_ms` is identical
across arms (unprofiled 22k 12.89 vs 12.92 s, 64k 26.96 vs 26.98 s, 130k 49.79 vs 49.81 s) — the
prefill runs are M=256, parts 8 both arms, untouched.

## 6. Why not the other indexer terms

`index_topk` is now the largest growing term after `index_score` is cut (3.70 ms/step at 130k,
8 × one-threadgroup-per-row radix passes; ~7.6 ms at 245k). It is sequential in its four radix
passes across the whole reach (one threadgroup a row; M=4 → 4 TGs on 80 cores), so splitting it
needs cross-part histograms or a two-launch reduction — not a one-slice grid cap. `index_candidates`
0.41 ms/step is one TG a row with the same shape. Candidate follow-up: `index_topk` multi-part
radix (global atomic histogram + second-launch threshold), or move `index_score` to simdgroup
matrices (would need a new bit-exact order/fixture). Leave for a future slice.

## 7. Rollback / gate / notes

- **Rollback knob:** `RADIANCE_INDEX_SCORE_SPLIT=8` (env, read once in `index_score_parts_cap()`)
  restores slice 125's 8-part `grid.y`; default 128. No config change, no kernel name, no ABI
  change, no fixture.
- `deploy/mac/mac-daily.yaml` untouched; `:8000` daily pid 85345 untouched (its traffic was
  paused by Bakon mid-slice; `:8020` killed after every arm, all `8020_dead`); no TF restart; no
  broad pkill.
- Code gate **`06878538f1fab7d9` PASS** on the branch working tree (build-host 202 tests green,
  build-mac, smoke-mac; the initial gate on the task commit hit the known ccache `__FILE__` trap
  — `text_test`/`quant_test`/`recipe_test` objects rebuilt with `CCACHE_DISABLE=1` and re-gated;
  `build/bin/radiance` relinked after the gate per the harness note). Final gate on this
  commit: **`c6eae5c71f849f39` PASS** on `6751f0de` (29.3 s: build-host 202 tests green,
  build-mac 5.8 s, smoke-mac ok).
- Artifacts host `~/.hermes/cache/scratch/m129/`: `run129.py`, `prof129.sh`, `probe129.sh`,
  `probe245.py`/`p245.sh`, `analyze129.py`, `bench129.mm`, `bench129b.mm`, `kb129.sh`, `mac/`
  (quiet logs `prof_on8q.log`, `prof_off8q.log`, `prof_on128q.log`, `prof_off128q.log`,
  `bench129*.log`, `kb129.log`, parsed `prof_*.json`), Mac `~/m129/`.
