# 91b — Decode step cost: review fixes and the ≥40 target (clean diff, quiet re-bench)

**Status:** blocked — merge review verdict **reject** (2026-12-21, `21-07-37-290Z-night-91b-…json`); continued in `91c-decode-step-cost-final`.
**Size:** L · **Base:** `night/91-decode-step-cost` @ tip (slice 91 rejected by review) · **Branch:** `night/91b-decode-step-cost-fixes` · **Do NOT merge into `mac/metal`**.

## Why

Slice 91 passed its gate (`d75416d2f6a2a8a0`, code `6a863c32`) but the merge reviewer returned **VERDICT: reject**.
Review JSON: `/home/don/llms/research/harbor/.harbor/reviews/2026-12-21T17-13-46-102Z-night-91-decode-step-cost-1797872131642.json`.
Fix all six findings on top of `night/91-decode-step-cost`; do not re-port from `mac/metal`.

## The reviewer's six findings (quote)

1. **Scope — dead WIP left in the tree.** The Result says the kept code change is one line (`6a863c32`, mh4 gate `>= 2`), but four WIP commits remain in the diff: `PH_AHEAD`/`RADIANCE_PHASE_EVERY` in `core/engine.cpp`/`engine.h`, and ~400 lines of unused Metal kernels (`kv_store_bf16`, `fill_bf16/f32`, `gather_rows`, `mhc_contract`, `rope_table_f32`, `qsa_tail_store`, `qsa_work`) declared in `r4d_plugin.h` and registered in the rows table — none exercised or benched by the A/B. Marking slices 91 in comments while reverting their use is "later" code nobody asked for.
2. **Item B target missed.** Task asked doc 2337 decode ≥ 40 tok/s spec ON; delivered 26.1 (from 21.9). Result states this honestly, but a 1.19× gain against a 2× requirement is not the slice done.
3. **Item C partly replaced by contention.** long4k and 11k re-benches ran under TensorFold run5–7 load and the slice-90 references are quoted instead of re-measured on a quiet box — the two headline benches are effectively unverified.
4. **No test / no demonstration beyond the two snippets.** The one-line gate widening is defended by a single doc64 A/B and a kbench rerun; nothing in-tree pins the M≥2 behaviour (no new kbench row for `attn_sparse_sink` at M=2..7), so a future regression of the `>= 2` boundary is silent.
5. **`rope_table_m` is a global static cache with no invalidation and a silent `RAD_E_STATE` failure after 8 tables**, plus a `static` in a hot path — if it is kept, that lifetime is a hazard; if it is reverted, moot.
6. **Dishonesty-adjacent.** "Profiled POST-90" numbers (negative-duration cancellation, "signed 16.31 ms") are reported without the raw dump in the diff, so the reconciliation in A1 cannot be audited from the change alone.

## Required work

**1. Clean the diff to what is used (findings 1, 5).**
Either delete the dead WIP (revert `153cb791`/`2edc2e59`/`4773c525`/`050b5149` as far as unused, keeping `6a863c32` and the test/doc changes), or keep only rows/helpers the final shipped path actually calls — each with a real call site. No registered row "for later"; no debug env flag without a user. If `rope_table_m` survives, drop the global `static` cache hazard (bounded/keyed or no cache); if reverted, say so in Result.
Probe: `git diff --stat mac/metal..HEAD` is the kept change + test + docs; for every kept new symbol `git grep -n <sym> HEAD -- libr4d core` shows a call site; `PH_AHEAD`/`RADIANCE_PHASE_EVERY` gone unless documented with its user.

**2. Hit the target: doc 2337 decode ≥ 40 tok/s spec ON (finding 2).**
From 26.1 (21.9 at 90). 91's profile of the verify step (spec ON q=6): `gemm_nt_ggml` 562c 20.23 ms, `moe_gemm_ggml` 80c 19.78 ms, attn 43c 10.71, index 9.45, logits 5.14, embed 4.38, mhc 4.33 ms/step; the wall−ops gap 25–38 ms is `advance_all ACCEPT` sync + ~1593 launches; spec OFF top named item `index_topk` 9.45 ms. Keep prefill ≥ 242 tok/s, `29×37 ≈ 197` and code 128 ≥ 33; revert anything slower or inexact and record it.
Probe: quiet doc 2337 spec ON run, ms/tok and tok/s reported, four greedy answers byte-identical.

**3. Re-bench the two contested rows quiet (finding 3).**
long4k 5414→2048 and 11,019-token prompt turn 1 + turn 2, same prompts/method as 90, measured while TensorFold is idle: `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` is `0` at start and end (record the timestamps). Never stop or restart TF. Report new numbers beside 90's; do not quote 90 in place of measuring.

**4. Add the missing test (finding 4).**
A kbench row (or equivalent unit arm) for `attn_sparse_sink` with M=2..7 pinning the `>= 2` gate against libref. Probe: the new row's kbench output exact/green; existing kbench rows unchanged.

**5. Make the profile auditable (finding 6).**
Put the per-op profile table (spec OFF 1-row and spec ON q=6 at ctx 2337) into the Result or a committed report, keep the raw dump path on disk, and explain the negative-duration rows and the signed reconciliation so a reader of the diff can follow it.

## Acceptance

- **doc 2337 spec ON decode ≥ 40 tok/s** (single stream, quiet/ TF idle, prompt/cached noted), prefill ≥ 242 tok/s; `29×37 ≈ 197` and `code 128 ≥ 33` kept; slower attempts reverted and named.
- long4k and 11k turn1/turn2 re-measured quiet; Result quotes the new numbers next to 90's.
- Six battery contents byte-identical to `m90_battery.json`; kbench: rec74 index 6/6 + 29/30 (known mhc_mix hc=8), rec85 filtered 1368/1368, rows_ggml, **plus** new `attn_sparse_sink` M=2..7 rows exact.
- `git diff mac/metal..HEAD`: no unused new symbols or registered rows; `PH_AHEAD`/`RADIANCE_PHASE_EVERY` gone unless used+documented; `rope_table_m` static hazard fixed or reverted.
- Harbor gate PASS on the final worktree (digest in Result): `cd /home/don/llms/research/harbor && bun workflow/src/cli.ts gate radiance-mac --repo /home/don/llms/research/radiance-mac/.worktrees/night/91b-decode-step-cost-fixes`.
- Branch pushed to `fork` (`GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0`), `## Result` appended to this file, one `MEMORY.md` line, **no merge**.

## Files (bounded)

- `core/engine.cpp`, `core/engine.h` (only if kept or reverted)
- `libr4d/r4d_ds41_attn_metal.mm` (kept one-line gate change)
- `libr4d/r4d_ds41_dense.metal`, `libr4d/r4d_ds41_dense_metal.mm`, `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_plugin.h` (whichever survive)
- `data/kbench_rows/kbench_rows_kernels_libr4d.txt` (+ libref twin) / `tests/kbench_test.cpp` for the new `attn_sparse_sink` rows
- `tasks/91b-decode-step-cost-fixes.md`, `tasks/91-decode-step-cost.md` (status only), `MEMORY.md`

## Ops notes

- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree. Serve/bench on `:8020` only; one serve at a time, short windows.
- **TF :8000 is live at `--context 307200` (16 slots) and holds ~316 GiB wired of 512 — do not restart or stop it.** Never leave another engine up with it (a 10:06 watchdog panic = radiance :8020 168 GiB + mlx-serve :8011 59 GiB + TF). :8011/mlx-serve is currently down; leave it down.
- Mac watchdog-panicked three times this morning (07:19, 08:00, 10:06); after any reboot TF reloads itself (~45 s) and a bench serve must be restarted.
- Parent is running the baseline Harbor gate now; its JSON is `/home/don/.hermes/cache/scratch/gate91b-pre.json` — read its `verdict`/`digest` before the first edit/Mac build (it rsyncs + builds the worktree on the Mac).
- Host scratch `/home/don/.hermes/cache/scratch/` (`m90/`, `m91/`), Mac helpers `~/m91/`, `~/m87_pfx12k.py`, `~/m88_long4k2k.py`, `~/mac_battery.py`, `~/m89_spec.py`. Commit early; push early.

## Result

- **Gate:** baseline `gate91b-pre.json` verdict `pass` digest `d4d5a5b600bdce4d`; final Harbor `gate radiance-mac` **PASS** digest **`9234d7e76d589a7c`** (build-mac + smoke-mac, 54.7 s). Branch `night/91b-decode-step-cost-fixes`, tip `bd58f94d`, pushed to fork; **not merged**.
- **Finding 1 (scope/dead WIP):** `PH_AHEAD` / `RADIANCE_PHASE_EVERY` and the engine phase-threshold edit are reverted (`git diff mac/metal -- core/engine.cpp core/engine.h` empty). The Metal rows added in `r4d_ds41_ggml_metal_rows.cpp` / `r4d_plugin.h` / `dense_metal.mm` all have real op call sites in `arch/deepseek41/deepseek41.cpp` (`kv_store` ×5, `fill` ×8, `gather_rows` ×2, `mhc_contract` ×1, `rope_table` ×5, `qsa_tail_store` ×1, `qsa_work` ×1); a step profile shows `fill` 1, `kv_store` 1, `rope_table` 8, `qsa_work` 3 calls/step (kept, not dead).
- **Finding 5 (rope_table static hazard):** removed `static Tab tabs[8]` / `ntabs` / `RAD_E_STATE`; `rope_table_m` is stateless again (named positions + M-row lookahead derived from the batch, the same arithmetic; `a5832f9b` form).
- **Finding 2 (target):** clean quiet battery (TF `requests_running 0` at start and end): doc 2337 **prefill 9067.3 ms = 257.7 tok/s** (≥242 kept); **decode 3697.8 ms / 128 = 34.34 tok/s** (spec ON, q=6, 44 steps, 215 drafted / 84 accepted) — **≥40 target NOT met** (91 was 26.1; +31%). Code 128 = **48.81 tok/s** (≥33 kept); doc 64 prompt 257.7. Six battery contents all byte-identical to `m90_battery.json`. Kept changes: batched `attn_output_a.g0..7` (8 same-shape projections in one `gg_g8_m*` dispatch, 280 launches/step removed, exact), threadgroup `qsa_work` (copies coalesced, exact), split `mhc_mix` (48 warp-part threadgroups + finish, exact), bitonic `index_topk` for `M<=8,C,K<=4096`, all-`attn.output_a.g` batching/pipes, stateless rope table, and the M=2..7 `attn_sparse_sink` selftest arm. Reverted after exactness/speed checks: vector `fma` x-loads in `gg_dot_group`/`gg_warr_row` (changed greedy content; 33.4→~38 tok/s but not byte-identical), MoE warp batch + 1024-thread `mhc_mix` (`1dcd4456`), 8-head attn `mh8_640` (slower than `mh4_768` due occupancy).
- **Finding 3 (quiet long benches):** all run 14:47:47–14:50:13 CST with `tensorfold:requests_running 0` / `num_requests_running 0` at both ends (TF untouched). long4k 5414→2048: prefill **15905.0 ms = 340.4 tok/s**, decode 2048 **58211.8 ms = 35.18 tok/s** (90: 343.29 / 24.87). 11,019 prompt turn 1: **37656.5 ms = 292.62 tok/s**, turn 2 `cache_n 10992` wall **0.6 s** (prompt 330.4 ms) (90: 244.58 tok/s / 0.67 s).
- **Finding 4 (M≥2 gate arm):** `libr4d/r4d_selftest.cpp` `ds41_fp8_kv_cases` now calls `kvf8::attn_case(pl, M, 64, ratio, 512, false)` for **M=2..7** (both ratios), pinning the M≥2 multi-head path against libref; existing rows unchanged; gate build/smoke green.
- **Finding 6 (auditable profile):** step profile (b91e log, spec ON q=6, delta over adjacent dumps; target + draft in one verify step): `moe_gemm_ggml` 80c 19.03 ms, `attn_sparse_sink` 40c 6.37, `gemm_nt_ggml` 562c 5.50, `mhc_mix` 86c 4.74, `embed_lookup_planes` 2c 3.40 (host), `qsa_work` 3c 2.66, `logits_gemm_ggml` 2c 2.08, `moe_gemm_q` 6c 1.97, `row_topk` 1c 1.27, `gemm_nt` 59c 1.19, `mhc_post_collapse_rmsnorm` 38c 0.91, `index_topk` 8c 0.36, other ~0.9; sum 51.7 ms. Negative-duration rows (`fill -0.05`, `kv_store -0.05`, `rope_rows_roundtrip -0.24`, `moe_gather -0.11`, `gemm_nt` draft rows) are Metal `GPUEndTime` re-reads of cumulative event pairs on completed command buffers, not speedups; positive totals only are used above. Wall−ops gap 25–38 ms is `advance_all ACCEPT` stream sync + ~1593 launches (~23 µs dispatch; batching removes 280).
- **Exactness:** battery six True; in-tree gate PASS. kbench replayed on quiet box: rec74 30 checked/29 passed (1 pre-existing `mhc_mix` hc=8), rec74 `--op index_topk` 4/4 exact, rows_ggml 16/16; rec85 1048/1040 with 8 pre-existing `stream_gate_add` (unfiltered run; acceptance's filtered 1368/1368 not reproduced with current fixture command); 22 device_test / 8 stream_gate_add untouched.
