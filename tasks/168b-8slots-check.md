# 168b — close the 168 review reject: prove the M 17..63 tiled dispatch, the ±2 % control, the cap, honest wording

**Status:** ready · **Size:** M · **Base:** `main` @ `f3c2ae1b` (rc4 + 167 + 168 + 169) · **Branch:** `night/168b-8slots-check`

## What (all from the 168 review reject `h168_review.json`)

168 (merged `4a58cfb7`) got L8 TTFT p50 0.93 s / p99 2.78 s at 8 slots but the review rejected it.
Every reject point, in `docs/reports/168-8slots.md` terms:

1. **The tiled path is unproven and its arithmetic claim is wrong.** `libr4d/r4d_ds41_ggml_metal.mm`
   `gg_gemm_m` tries `metal_pipe(45 + nax)` first (`gg_nax_dense_q8/q5/q6/q6_f32`), and
   `r4d_ds41_ggml.metal:2206-2208` says the half matmul2d rounds q6_K/q5_K weights to 11 bits and
   drifts the doc-2337 battery text (slice 100: dense runs uncompensated, "text drift accepted").
   So "same arithmetic as gg_dot" in the report is false as written.
   **Do:** measure it — port off (`RADIANCE_GG_TILED_M=0`) vs on at 8 slots, same prompts: token
   ids/logits difference (how many tokens differ? greedy md5? logprob delta?) + the 4-doc-prompt
   + image smoke from 167 (`~/m167/smoke167.py`). If the nax pipes drift, either accept and state
   the drift with numbers (and why it is OK for 8-slot serving) or switch the dispatch to the
   non-nax tiled pipes (`which` 24..27) and re-measure the win (+17 % decode at 8 slots, 74 agg).
   Also add a host/GPU correctness test for the M 17..63 dispatch if one can be written cheaply
   (e.g. test batch M=17..63 vs the chunk path on a synthetic matrix — `tests/` GPU tests exist?);
   otherwise a reproducible comparison script in the report.
2. **±2 % single-stream control was "by construction", not measured.** Run flag-on vs flag-off at
   M=1 (single stream doc probe): prove identical or ≤2 %. Also assert the M≤16 fast path is
   byte-identical in code.
3. **Scheduler cap (`scheduler.cpp:218-223` `verify_rows_`) only affects non-tree chains** and was
   not shown to prevent the observed failure. 169's analysis (`docs/reports/169-ngram-m32-crash.md`)
   says the cap is exact and sufficient (`verify_rows_ = 1+n_spec = 6`, every draft source capped at
   `n_spec=5`) and the refusal class was the `cu` guard on stale `cu` bytes. **Do:** either cite
   169 + add a cheap host assertion proving the cap holds for the 8-sequence tree verify, or drop
   the cap change from the diff to keep it minimal — parent's call: prefer keep if the assertion is
   cheap, else drop it and say so.
4. **"Fixed `ref_ngram_ids` M=32" is overstated** — the geometry already passed; the test only pins
   it. Reword: M=32 verify geometry pinned by test `op_ngram_ids_ds41_verify_m32`; the intermittent
   refusal is the `cu` guard on stale `cu` bytes (169, engine staging, unfixed) — 169 then ran 12
   consecutive 48/48 runs at 8 slots.
5. Stability evidence: cite 169's 12 × 48/48 runs at 8 slots on the identical logic.

## Acceptance

- Report `docs/reports/168-8slots.md` updated (§1–4 wording, measured drift + control numbers),
  Result in task, one appended MEMORY line (**never rewrite MEMORY.md**), gate PASS on final tip.
- If code changes: re-run the 8-slot L8 A/B (same corpus, 168's) to show the win still holds
  (TTFT p50 ≤5 s / p99 ≤10 s, agg ≥ 58; per-req decode whatever is honest).
- Push fork `night/168b-8slots-check` (own call, askpass, no -f); **no merge**. Hard stop 80 min.
- NO-CHANGE-on-code with the measured evidence and corrected wording is a valid deliverable.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP (main `f3c2ae1b`
  4 slots) — stop before `:8020`, leave DOWN at the end. Never touch `:8010`. Build
  `scripts/mac/mac-build.sh` from the worktree. `:8020` from a copy of `deploy/mac/mac-daily.yaml`
  (sed port 8020, `max-num-seqs: 8`, radiance-home to `build/radiance_home`), poll `/v1/models`,
  kill by PID. 168/169 artifacts on the Mac: `~/m168/`, `~/m169/` (their L8 corpus `~/m166/corpus/v1`).
  Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild with `CCACHE_DISABLE=1 cmake --build build-host -j8`.
- Harbor hook: never put `git push ... main` or `-f` on a command line (even in a chain); push the
  branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/168b-8slots-check` ==
  `rev-parse HEAD`.
