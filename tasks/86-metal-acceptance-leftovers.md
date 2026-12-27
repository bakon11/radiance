# 86 — Haiku draft-head acceptance + leftovers (rope, mhc rmsnorm, gemm_nt_f32 small-N)

Size M · Base `mac/metal` @ `81150a1c` · Branch `night/86-metal-acceptance-leftovers`
Harbor recipe: `radiance-mac`. Gate must be PASS (digest recorded) before finishing.
**Do NOT merge into `mac/metal`.** Commit + push `night/86-metal-acceptance-leftovers` to `fork`, fill Result + MEMORY.md.

## Where we are (slice 85 Result, quiet Mac `:8020`, `mac85.yaml` = `mac84.yaml`)

- `mac/metal` @ `81150a1c`, gate `e823193e4fdd4ce5` PASS.
- Spec ON quiet: `29x37` **203.20–205.13** tok/s (14.6 ms/step, 3.0 tok/step, accepted **1/5**),
  `17x23` **56.95–57.12** (4.0 tok/step, 6/10), `Hello` **20.51–20.54** (2.0, 6/20),
  **winter haiku 12.09** (118.9 ms/step, 1.438 tok/step, accepted **6/80**) — the one prompt where
  spec ON is *slower* than spec OFF.
- Spec OFF quiet: 29×37 22.80–22.84, 17×23 20.22, haiku **15.80–15.81**, Hello 20.22–20.30.
- Four answers byte-identical both configs (`1073`; exact haiku; `**391`; `Hello! How can\n can I help`).
- Verify 14-row block **75.92–76.48 ms**: `gemm_nt_ggml` 26.72/550, `moe_gemm_ggml` 19.69/80,
  `attn_sparse_sink` 9.38/43, `logits_gemm_ggml` 5.14/2, `mhc_mix` 4.06/86, `gemm_nt` 2.16–2.22/61,
  `moe_gemm_q` 1.97/6, `gemm_nt_f32` **1.66–1.68/46** (regressed from 1.04 — slice 85's 4-col
  threadgroups on small-N M=1), `rope_rows_roundtrip` **1.51/40** (was 1.22), `row_topk` 1.28/1,
  `cast` 1.05–1.23/12, `mhc_post_collapse_rmsnorm` **0.99–1.05/38**, `stream_gate_add` 0.30/2.
  Proposal block 8.04–8.39 ms. Host-fallback op types 24.
- Acceptance context (slice 84 note): with `spec-ngram: 0` the hybrid only proposes via prompt lookup
  when it matches ≥8 tokens back; the haiku has no such span, so all its proposals are the DSpark
  head's. `daily-host.yaml` (AMD, same `.rad` family) has: `num-speculative-tokens: 5`,
  `spec-ngram: 0`, `draft-hybrid: on`, `draft-expert-placement: host`; its comment says
  "spec-ngram 12 forced draft_head_off; 0 loads the container's native 5-token DSpark block head and
  draft-hybrid lets prompt lookup fill in on long matches".
- Working memory: **"drafter never trained"** — the DSpark head ships with the `.rad` untrained, so low
  acceptance on prose is plausible; the job is to prove or disprove that it is a Mac-side loss.

## Scope

### A. Draft-head acceptance (diagnosis first; config experiments allowed; no code change unless safe)

1. **Per-position acceptance counters** for the four prompts: for proposal slots 0..4, how many were
   accepted at each slot (and what the per-step acceptance is). Does slot 0 get accepted and 1..4 die,
   or nothing at all? Print the DSpark head's top-1 proposal vs the trunk's actual token for the rejected
   ones (first few steps) so we can see whether it is near-miss or garbage.
2. **AMD same-prompt compare (read-only, ONE small request).** Send the winter haiku prompt — the
   exact prompt from the Mac bench (`~/ai/models/radiance-ds41/quiet_bench85.py`; it produced
   `Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still.`) —
   to the AMD daily `:8010` (OpenAI-compatible `/v1/chat/completions`, greedy, max_tokens ~90) and
   record its tok/s + any usage/completion detail fields. If `:8010` is down, note it and move on —
   never restart anything on the AMD box.
3. **Spec-knob sweep, text must stay byte-identical** (verify is exact so the greedy text cannot
   legitimately change — prove it stays identical): try `spec-ngram` ∈ {0, 4, 6, 8} and `draft-hybrid`
   on/off and `num-speculative-tokens` 3 vs 5 on the haiku (+ Hello, 17×23, 29×37) and report
   acceptance / tok/s per config. Read how `spec-ngram` and `draft-hybrid` gate the DSpark head first
   (`daily-host.yaml` comment says spec-ngram 12 forced draft_head_off). Do NOT bake a Mac daily config
   — slice 87 does that; just report which setting is best per prompt and whether one config dominates.
4. Short conclusion note: is haiku 12.09 tok/s a Mac loss or the untrained head's nature? If there is
   a safe, strict win (e.g. hybrid declines faster), land it.

### B. Leftover rows (exact-order)

5. `gemm_nt_f32` small-N M=1 regression: **1.04 → 1.66–1.68/46** (slice 85's row-tiled dense kernel
   uses 4-column threadgroups even at small N → too few threadgroups). Pick the MT tile / threadgroup
   width by N so small-N M=1 is back to ≤1.04 ms while keeping the slice-85 large-N win.
6. `rope_rows_roundtrip` **1.51/40** (was 1.22 — check why it rose; Metal row if not already, else
   revert/restore the slice-83-era row).
7. `mhc_post_collapse_rmsnorm` **~1.0/38**: Metal row if it is still host.
8. `cast` 1.05–1.23/12: only if an obvious exact win.
9. Whatever else the refreshed profile shows as cheap and exact (do not re-open `gemm_nt_ggml` 26.7/550,
   `moe_gemm_ggml` 19.7/80, `attn_sparse_sink` 9.38/43, `mhc_mix` 4.06/86 — those are for later).

### C. Bench + proof (same discipline as 85)

10. Quiet spec ON (29×37, 17×23, Hello, haiku) and spec OFF — 3 reps, TensorFold idle before/after
    each accepted rep; four answers byte-identical both configs; refresh `--profile-ops`;
    kbench vs libref for touched rows; gate PASS; commit + push; Result + MEMORY.md.
    Do not chase prefill first-touch (`token_map` 2.07 s) or the Mac daily config — slice 87.

## Discipline

- Build `scripts/mac/mac-build.sh`; SSH `-i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`;
  single rsync target `~/ai/src/radiance-mac`; `:8020` only, `cache_n` 0, stop when done; never touch
  TensorFold `:8000`/LaunchAgent or restart AMD `:8010`.
- Exactness: scalar summation order = libref; kbench fixture + the four serve answers byte-identical
  (slice-82 `uint4` lesson: kbench passed, haiku changed → reverted).
- `/home` ~93% full: if the host build hits ENOSPC, delete `build-host` in OLD merged worktrees
  (`.worktrees/night/70..84-*/build-host`, recomputable), never model files.
- Harbor gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json --repo <worktree>`;
  evidence under `~/llms/research/harbor/.harbor/evidence/`.
- Pre-existing caveats unchanged: rec74 libref host `mhc_mix` hc=8 mismatch, 22 unrelated Metal
  `device_test` fails, `attn_sparse_sink` `precise::exp` rel 5.34e-05, stale iq2/iq3 `rows_*` fixtures,
  M=1-only MXFP4 fixture, rec85.rkb 8 libref-ignores-mask `stream_gate_add` fails, `--profile-ops`
  negative GPUEndTime tail rows and the host `embed_lookup_planes` 49.4/2 sync-attribution artifact.


## Result

Gate `radiance-mac` **PASS** · digest `971f5a6bf8a70c42` · branch `night/86-metal-acceptance-leftovers`
committed + pushed to `fork`, **not merged** into `mac/metal`. Worktree
`/home/don/llms/research/radiance-mac/.worktrees/night/86-metal-acceptance-leftovers`.
Evidence: `~/llms/research/harbor/.harbor/evidence/2026-12-20T19-29-39-740Z-radiance-mac-971f5a6bf8a70c42.json`
(build-host 177/177, build-mac 5.1 s, smoke-mac `radiance-on-mac-ok`).

**A. Haiku draft-head acceptance — diagnosis (no safe strict win from config; no Mac loss found).**

Per-position counters (`/stats.draft_positions` deltas, one quiet request per prompt, macro `dpos`
`reached/accepted`):

| prompt | pos 0 | pos 1 | pos 2 | pos 3 | pos 4 | total accepted / drafts | decode steps |
|---|---|---|---|---|---|---|---|
| haiku | 16/4 | 4/2 | 2/0 | 0/0 | 0/0 | **6/80** | 16 |
| `29x37` | 1/1 | 1/0 | 0 | 0 | 0 | 1/5 | 1 |
| `17x23` | 2/2 | 2/2 | 2/1 | 1/1 | 1/0 | 6/10 | 2 |
| `Hello` | 4/3 | 3/1 | 1/1 | 1/1 | 1/0 | 6/20 | 4 |

The haiku head is not "slot 0 works then dies": it is 4/16 at slot 0, 2/4 conditional at slot 1,
0/2 at slot 2; slots 3-4 were never reached. The replay trace added at `engine.cpp` (trace level
only) prints drafts and target tokens for every verify; haiku's 12 slot-0 rejections are confident
wrong tokens, not near misses: step 1 draft top-1 34719 vs target 2846; step 4 4213 vs 734; step 5
4213 vs 9687; step 6 124525 vs 4465; step 7 38571 vs 270; step 8 4213 vs 51099; step 10 20227 vs
309; step 11 20227 vs 14; step 12 12596 vs 5403; step 13 8626 vs 14; step 14 12596 vs 305; step 15
12596 vs 2413. Accepted steps confirm it is a working drafter when the next token is peaked: step 2
13740+34719 accepted (then 34719 vs 2466 rejected), step 3 14725+989 accepted (then 29140 vs 72937),
step 9 989 accepted (then 95193 vs 35335), final step 16+1 accepted (then cut at 1=EOG); `Hello`
accepted a 4-token run (`342 1694 440 4316`) and `17x23` runs of 4+2. Repeated collapsed top-1
proposals (4213 x3, 12596 x3, 20227 x2) on prose are the signature of a weak/never-trained block
head, not numerical corruption; the DSpark proposal block is all Metal device rows (only trivial
host rows `dflash_select`/`gather_rows`/`kv_store`/`rope_table`). **Conclusion: haiku 12.63 tok/s is
the head's proposal quality on prose, not a Mac-side verify/kernel loss.** AMD same-prompt compare
could not be taken: `:8010` was down all session (connection refused on `127.0.0.1:8010` and
`192.168.1.173:8010`); nothing on the AMD box was restarted, and no request was sent.

Spec-knob sweep (`mac86-sweep-*.yaml`; 2 reps x 4 prompts each; every answer byte-identical across
all ten configs — haiku `4844c23e1041c41d`, 29x37 `be1722b1d104ffb2`, 17x23 `7da5942d2d08f248`,
Hello `4a134b7d15d09de3`):

| config (nspec/ngram/hybrid) | 29x37 | haiku | 17x23 | Hello | notes |
|---|---|---|---|---|---|
| 5/0/on (baseline) | 1/5 acc, **205.15** tok/s* | 6/80 acc, **12.63** tok/s* | 6/10 acc, **59.32** tok/s* | 6/20 acc, **21.43** tok/s* | quiet (from `mac86-on.jsonl`) |
| 5/0/off | same 1/5, 156.10 tok/s | same 6/80, 11.12 | same 6/10, 51.57 | same 6/20, 16.08 | identical acceptance/text; slower in this clean pair |
| 3/0/on, 3/0/off | refused at boot | — | — | — | DSpark block head is fixed 5 tokens: `run --num-speculative-tokens 5 (or auto)` |
| 3/3/on, 3/3/off | no lookup; spec-off step count | no lookup | lookup 4 proposals / 9 drafts / 3 held hits; still 7 steps (no gain) | no lookup | head off (`spec-ngram>0` forces `draft_head_off`); hybrid inert |
| 4/4/on, 4/4/off | same | same | lookup 4 / 16 / 3; no step gain | same | identical content |
| 6/6/on, 6/6/off | same | same | lookup 4 / 24 / 3; no step gain | same | identical content |
| 8/8/on | **24.24** clean tok/s | **16.85** clean tok/s | **18.49** clean tok/s | **18.61** clean tok/s | = spec-off (24.36 / 16.92 / 21.6 / 21.67); 9-row verify with 0 accepts is slightly slower than spec-off |
| 8/8/off | same acceptance/text | same | same | same | TensorFold was busy (clean=0) for most non-8x reps; acceptance and hashes unaffected |

`*` quiet 3-rep values. Most other spec-ngram reps ran while TensorFold had a request running
(`clean=0`; TensorFold was busy for much of the sweep): their contended tok/s span 7.5–16.6
(`29x37`), 7.7–11.3 (haiku), 8.5–12.3 (`17x23`), 8.2–12.7 (`Hello`) — acceptance and hashes are
unaffected; the clean `8/8/on` row is the comparable speed for the ngram family. Prompt lookup
(`spec-ngram` 3/4/6/8) only fired on `17x23` (4 proposals,
held_drafts 9/16/24/32, 3 held hits) and gave **no net decoded-step gain on any of the four
prompts**; on haiku it is indistinguishable from spec-off (tok/step 1.045, 22 steps). DSpark
(`ngram 0`, nspec 5, hybrid on) dominates 29x37 (8.4x spec-off), 17x23 (2.75x) and Hello (0.99x),
while haiku remains the only prompt where spec ON loses to spec OFF (12.63 vs 16.91). No single
setting dominates every prompt; no Mac daily config was baked (slice 87). Window 3/4/6/8 with
`draft-hybrid` on/off are equivalent because `spec-ngram>0` removes the chain head; new specs:
`num-speculative-tokens` 3 is only valid with `spec-ngram: 3` (DSpark block head refuses 3 at
startup).

**B. Leftover Metal rows (exactness-safe; no HIP/ABI change):**

1. **`gemm_nt_f32` small-N regression — fixed and beat the old 1.04 bar.** `r4d_ds41_dense.metal`
   gains guarded row-tile kernels `ds_gemm_nt_f32_t1..t4` (+ existing `_m8` guarded); the dispatch
   in `r4d_ds41_dense_metal.mm` now picks the row tile by available threadgroups: it takes the
   largest MT from {8/6/5/4/3/2/1} whose `ng * ceil(M/MT) >= 768` (80 GPU cores x 4 warps x 4
   cols/group), falling back to MT=1; exact buckets stay for MT==M<=6 and the large-N path keeps
   slice 85's row tile. Verify-row `gemm_nt_f32` **1.562–1.676 ms/46 → 0.284–0.476 ms/46**
   (per-call 34.0–36.4 -> 6.2–10.3 us; 40 of the calls are N=384 K=5120). Peak kbench timing on
   the new tiles: N=384 M=6 31.99 us (was 68.43), N=128 M=6 24.07 (was 70.11), N=1024 M=6 44.38
   (was 67.94).
2. **`rope_rows_roundtrip` — fused single-pass Metal row.** Added `ds_rope_rows_roundtrip` in
   `r4d_ds41_attn.metal` (+ `RopeRtA`, pipe `P_ROPE_RT`), the Metal counterpart of the HIP
   `rope_rt_kernel`: one thread a column, gptj partner by `simd_shuffle_xor(1)` in the same
   simdgroup, forms the bf16-rounded rope value then folds the block amax with `ds_xor_maxf`
   (block 1..32, gptj, even head_dim/off) and rounds via `ds_roundtrip`; non-lane geometries keep
   the two-launch fallback. No libref host row exists for this fused op; `fused74.rkb` staged
   fixture 3/3 exact (worst rel 0) including this row, and the four serve answers are byte-identical.
   The profile row becomes a negative timestamp artifact (52 calls, -2.05..-1.87 ms, like other
   single-launch rows) so per-call time is below the profiler's ordering resolution; the unprofiled
   deltas are the speed evidence (haiku 118.85 -> 113.79 ms/step).
3. **`mhc_post_collapse_rmsnorm` — fused single-kernel row.** Added
   `ds_mhc_post_collapse_norm` in `r4d_ds41_attn.metal` (+ `PostNormA`, pipe `P_POSTN`): one
   threadgroup (256 threads) per row; thread forms every output stream k (post order), stores `out`
   with `f2bf_nq`, collapses `pre * out` in k order with `ds_bf16`, stores `x`, folds the stored
   bf16 into the norm's 256-lane sum partition in column order and writes `y` on the second pass.
   HC is templated 2..8. Verify row **0.765–0.839 ms/78 → 0.463–0.612 ms/78** (9.8–10.8 ->
   5.9–7.8 us/call); `fused74.rkb` 3/3 exact (rel 0), serve answers unchanged.
4. **`cast` left unchanged** (0.653–0.987 ms/12, no obvious exact win); `mhc_collapse_rmsnorm`
   (4 calls) and `rmsnorm_rope_roundtrip` untouched.
5. Added a trace-only verification diagnostic in `core/engine.cpp` (prints `n_spec/accepted`, the
   draft ids and the target ids per verify at trace log level; off at default log level) used for
   the A1 proposal-vs-trunk table.

**C. Bench (quiet Mac, `:8020` only, cache_n 0, TensorFold idle before/after every accepted rep;
3 reps; `mac86-on.jsonl` / `mac86-off.jsonl`; configs `mac85.yaml` / `mac85-off.yaml` = slice 85):**

| prompt | spec OFF quiet tok/s (ms/token) | spec ON quiet tok/s | ON ms/step | ON tok/step | draft accepted | slice-85 ON tok/s |
|---|---|---|---|---|---|---|
| `29x37` | **24.36–24.37** (41.05) | **204.73–205.89** | 14.57–14.65 | 3.0 | 1 / 5 | 203.20–205.13 |
| winter haiku | **16.91–16.92** (59.13) | **12.63** | 113.79–113.82 | 1.438 | 6 / 80 | 12.09 |
| `17x23` | **21.57–21.60** (46.30) | **59.33–59.39** | 67.36–67.43 | 4.0 | 6 / 10 | 56.95–57.12 |
| `Hello` | **21.67** (46.15) | **21.46** | 93.19–93.20 | 2.0 | 6 / 20 | 20.51–20.54 |

All four answers byte-identical in both configs and all ten sweep configs: `1073`; exact winter
haiku `Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still.`;
`17 multiplied by 23 is **391`; `Hello! How can\n can I help`. Spec OFF is faster than slice 85 on
every prompt (no regression); spec ON improves on slice 85 on every prompt (the fused rows cut the
verify step).

**Profile refresh (`mac86-profile.log`, 27 tables, same 4-prompt 1-rep sequence as slice 85;
quiet before/after):** accepted-verify rows across the 19 single verify deltas:
`gemm_nt_ggml` 26.20–29.79/562, `moe_gemm_ggml` 19.60–21.79/80, `attn_sparse_sink`
9.32–10.27/43, `logits_gemm_ggml` 5.115–5.164/2, `mhc_mix` 4.075–4.512/86, `gemm_nt` 1.280–1.931/67,
`moe_gemm_q` 1.894–2.066/6, **`gemm_nt_f32` 0.284–0.476/46** (was 1.562–1.676/46),
**`rope_rows_roundtrip` -2.053..-1.869/52** (negative single-launch timestamp artifact; the 40-call
n_head=64 row was 1.51 before), `row_topk` 1.269–1.279/1, `cast` 0.653–0.987/12,
**`mhc_post_collapse_rmsnorm` 0.463–0.612/78** (was 0.765–0.839/78), `stream_gate_add`
0.295–0.409/2. Including the profiler's negative rope tail the 13-row block is 68.95–76.85 ms
(positive-only 70.95–78.75; slice-85 14-row block 75.92–76.48 included host `sample_argmax` 2.20
which is now a device row below the display cutoff). Proposal-only block raw total 5.37 ms
(positive-only 7.60; slice-85 8.04–8.39 incl. host `sample_argmax`). Host-fallback op types **24**
(unchanged; the 4 fused device-only rows are still device-only). `--profile-ops` negative-tail
artifact unchanged.

**Kbench vs libref (final build):** `rec85m6.rkb --all-rows` **1272 checked / 1272 passed / 0
failed / 888 capped**, worst rel_l2 4.202e-04 (covers M=1,2,4,6; M=3/5 remain fixture-less);
`--op gemm_nt_f32 --all-rows` **80/80**, worst 1.542e-06; `fused74.rkb --op rope_rows_roundtrip --op
mhc_post_collapse_rmsnorm` **3/3**, worst 0 (staged refs; neither fused op has a libref host row).
No HIP/ABI/plugin schema change; `gemm_nt`, `moe_*`, `attn_sparse_sink`, `mhc_mix` untouched.

**Files:** `core/engine.cpp` (trace only), `libr4d/r4d_ds41_attn.metal`,
`libr4d/r4d_ds41_attn_metal.mm`, `libr4d/r4d_ds41_dense.metal`, `libr4d/r4d_ds41_dense_metal.mm`,
`tasks/86-metal-acceptance-leftovers.md`, `MEMORY.md`. Mac artifacts (not committed):
`mac86-diag.yaml`, `mac86-profile.yaml`, `mac86-sweep-*.yaml`; `mac86-on/off.jsonl`, `mac86-sweep/`,
`mac86-profile.log`, `mac86-diag-serve.log`, `rec86-*.log`, `f32new2.md`, `sweep86.sh`,
`sweep_bench86.py`, `diag_bench86.py`. `:8020` stopped at end; TensorFold `:8000`/LaunchAgent
untouched; AMD `:8010` was already down and was not restarted.

**Open for slice 87:** prefill first-touch (`token_map` 2.07 s etc.) and the Mac daily config bake;
AMD same-prompt acceptance compare once `:8010` is back; `gemm_nt_f32` M=3/5 fixture-less;
`hybrid off` timing anomaly (identical acceptance/text, measured slower clean pair — likely
TensorFold overlap, no change made); `cast` n=6144 row unexplained ~0.5 ms/call; `mhc_collapse_rmsnorm`
(4 calls) and `rmsnorm_rope_roundtrip` remain two-launch (negligible in profile).
