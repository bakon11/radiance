# 91c — Decode step cost: close the review, hit ≥40, prove every new symbol

**Status:** blocked — merge review verdict **reject** (2026-12-22, `00-42-31-216Z-night-91c-…json`, see `91d-decode-closeout`); gate `c21737c5cedddb0f` PASS.
**Size:** L · **Base:** `night/91b-decode-step-cost-fixes` @ `2eff4203` · **Branch:** `night/91c-decode-step-cost-final` · **Do NOT merge into `mac/metal`**.

## Why

91b passed its gate (`9234d7e76d589a7c`, tip `2152d572`) and was **rejected again** by the merge reviewer.
Review JSON: `/home/don/llms/research/harbor/.harbor/reviews/2026-12-21T21-07-37-290Z-night-91b-decode-step-cost-fixes-1797886979737.json`.
Everything below is on top of `night/91b-decode-step-cost-fixes`; the 91b gains (34.34 tok/s, batched `attn_output_a.g`, bitonic `index_topk`, split `mhc_mix`) stay unless a measurement kills them.

## The reviewer's six points (quote)

1. **Scope — dead WIP still in the tree.** "Commit `153cb791`'s `PH_AHEAD`/`RADIANCE_PHASE_EVERY` and the 400 lines of Metal rows the reviewer called dead were 'kept with real call sites', not deleted. But `git grep -n r4d_rad_kv_store_bf16|r4d_rad_fill_bf16|r4d_rad_fill_f32|r4d_rad_gather_rows|r4d_rad_mhc_contract_bf16|r4d_rad_qsa_tail_store -- arch core` returns 0 hits — the ops are bound by name (`op(b, "kv_store", …)`) and its new rows are *candidates* selected by the plugin rows table, not live on every path; the Result's 'arch call sites' line conflates the two. The original finding stands: ~400 lines of kernels + rows registered and none demonstrated by the A/B."
2. **Target still missed.** Task and Acceptance say **doc 2337 spec ON decode ≥ 40 tok/s**; delivered **34.34 tok/s**. "Also `29×37 ≈ 197` is in the Acceptance 'kept' list and was never re-measured quiet in 91b (only 91's noisy 31.7)."
3. **Acceptance item unchecked/contradicted.** "`rec85 filtered 1368/1368` is not reproduced; Result reports **1040/1048 unfiltered** … An acceptance criterion left failing is not a pass."
4. **Findings 4 and 6 not done as asked.** Finding 4 asked for **a kbench row** for `attn_sparse_sink` M=2..7 (`data/kbench_rows/kbench_rows_kernels_libr4d.txt` + libref twin); the diff adds 3 lines to `r4d_selftest.cpp` instead (`git diff mac/metal..HEAD -- data tests` is empty), no kbench row/twin exists. Finding 5/6 asked for the per-op profile table **or a committed report**; the Result keeps only the 11-line delta list that conflicts with the Task's own numbers (`gemm_nt_ggml` 20.23 → 5.50, `attn` 10.71 → 6.37), and no raw dump path on disk is named.
5. **Wrong-question changelist.** The Task's bounded files list is `attn_metal.mm` (one-line gate), `dense.metal`/`dense_metal.mm`/`ggml_metal.mm`/`ggml_metal_rows.cpp`. 91b added 800+ lines across **all five** (bitonic `index_topk`, split `mhc_mix`, `gg_warr`/`gg_g8` batching) because it chased ≥40; it still missed. "…the Result doesn't explain why the new kernels are in scope."
6. **Risk / not checked.** "the `gg_g8` static pending-batch (`g_g8`) is a new single-slot global with no test of its flush-on-stream-change path, and `mhc_mix`'s split arm engages silently whenever the caller passes `scratch`."

## Required work — one probe per point

**1. Reach ≥40: doc 2337 spec ON decode ≥ 40 tok/s, quiet** (single stream; TF `requests_running 0` at start and end, timestamps noted). Now 34.34. Measured ops are 51.7 ms/step; the wall gap is 25–38 ms = `advance_all ACCEPT` stream sync + ~1593 launches (~23 µs each). Levers, in order:
   - a **Metal `advance` kernel** (`core/sched/advance.hip` + `advance_impl.h` is the HIP shape: one thread per row, one dispatch in stream order) to replace the host round-trip at ACCEPT;
   - fuse/pipe the remaining small ops (`moe_gemm_q`, `row_topk`, `logits_gemm_ggml`, `mhc_*`) and cut dispatch count;
   - `moe_gemm_ggml` is 19.0 ms of the 51.7 — the biggest single target.
   Keep prefill ≥ 242; code 128 ≥ 33; **re-measure `29×37` quiet** (91b didn't) and keep ≈197; revert anything slower/inexact and name it in Result.

**2. Delete or prove the un-demonstrated rows (point 1).** Remove the fake call-site evidence: either delete `r4d_rad_kv_store_bf16`, `r4d_rad_fill_bf16`, `r4d_rad_fill_f32`, `r4d_rad_gather_rows`, `r4d_rad_mhc_contract_bf16`, `r4d_rad_qsa_tail_store` (and their plugin/rows registrations + table entries) or keep a specific one only with a probe that fails without it (a test that breaks, or a per-step profile count showing the op executes). The final diff must contain no new Metal op whose only evidence is "registered in the rows table". For every kept new symbol, Result names the probe that needs it.

**3. kbench rows, not just a selftest arm (point 4).** Add `attn_sparse_sink` M=2..7 rows to `data/kbench_rows/kbench_rows_kernels_libr4d.txt` **and** the libref twin in the same format as existing rows (keep the `r4d_selftest.cpp` arm too if you like). kbench exact on the quiet box; state the command.

**4. Committed profile report (points 4/6).** Add `docs/reports/91c-decode-profile.md` with: (a) spec OFF 1-row per-op table at ctx 2337; (b) spec ON q=6 verify-step table; (c) the raw dump path on disk (Mac + host); (d) explicit reconciliation of the two numbers the reviewer flagged — `gemm_nt_ggml` 20.23 ms (91, 562 calls) vs 5.50 ms (91b) and `attn` 10.71 vs 6.37 — say why they differ (delta-over-adjacent-dump vs total? batching? call count) and which is authoritative; (e) the negative-duration explanation (`GPUEndTime` re-reads).

**5. rec85 (point 3).** Find the filtered command that gives **1368/1368** (the acceptance text's figure) or state the exact command, filter and count that supersedes it — and make the Result's acceptance line match the command output word for word. No "not reproduced" left in Result.

**6. Close the risk notes (point 6).** `g_g8` pending batch: a test of its flush-on-stream-change path (selftest/kbench arm), or make it stateless with the batch. `mhc_mix` split arm: state its condition in Result (and in a comment where it engages) — it must not engage silently.

**7. Scope honesty (point 5).** `## Files (bounded)` below now lists every file the final diff touches. If the work needs another file (e.g. a Metal `advance` dispatch point), name it in Result as "added because …". Result: one line per reviewer point, no claim without its probe.

## Acceptance

- **doc 2337 spec ON decode ≥ 40 tok/s** quiet; prefill ≥ 242; code 128 ≥ 33; 29×37 quiet ≈ 197.
- long4k 5414→2048 and 11k turn1/turn2 re-measured quiet (TF `requests_running 0`, timestamps) — report next to 91b's (340.4 / 35.18; 292.62 / 0.6 s).
- Six battery contents byte-identical to `m90_battery.json`.
- kbench: existing rows + new `attn_sparse_sink` M=2..7 rows exact; rec85 filtered command reproduces the number quoted; rec74 6/6 index + 29/30 (known `mhc_mix` hc=8), rows_ggml.
- `git diff mac/metal..HEAD`: every new symbol has a named probe or is gone; no `PH_AHEAD`/`RADIANCE_PHASE_EVERY`; no static tab cache.
- Harbor gate PASS on the final worktree (digest in Result): `cd /home/don/llms/research/harbor && bun workflow/src/cli.ts gate radiance-mac --repo /home/don/llms/research/radiance-mac/.worktrees/night/91c-decode-step-cost-final`.
- Branch pushed (`GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push fork night/91c-decode-step-cost-final`), `## Result` appended here, one `MEMORY.md` line, **no merge**.
- If ≥40 cannot be reached, say the best quiet number and which lever remains — never claim it met.

## Files (bounded)

- `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`, `libr4d/r4d_ds41_dense.metal`, `libr4d/r4d_ds41_dense_metal.mm`, `libr4d/r4d_ds41_ggml.metal`, `libr4d/r4d_ds41_ggml_metal.mm`, `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_plugin.h`, `libr4d/r4d_selftest.cpp`
- `core/sched/advance*` (only if a Metal advance kernel lands; list its dispatch hook file in Result)
- `data/kbench_rows/kbench_rows_kernels_libr4d.txt`, `data/kbench_rows/kbench_rows_kernels_libref.txt`
- `docs/reports/91c-decode-profile.md`, `tasks/91c-decode-step-cost-final.md`, `tasks/91b-decode-step-cost-fixes.md` (status only), `MEMORY.md`

## Ops notes

- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree. Serve/bench only on `:8020`, one serve at a time, short windows.
- **TF :8000 is live at `--context 307200` (16 slots, ~316 GiB wired of 512) — never stop or restart it.** Never leave another engine up (10:06 watchdog panic = radiance :8020 + mlx-serve :8011 + TF; `:8011` is down — leave it down). Mac panicked 3× this morning (07:19, 08:00, 10:06); after a reboot TF reloads itself ~45 s and the serve must be restarted.
- Quiet bench rule: read `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 at start and end; timestamps in Result.
- Parent is running the baseline gate now: `/home/don/.hermes/cache/scratch/gate91c-pre.json` — read `verdict`/`digest` before the first edit or Mac build.
- Scratch: `/home/don/.hermes/cache/scratch/` (`m90/`, `m91/`), Mac `~/m91/`, `~/m87_pfx12k.py`, `~/m88_long4k2k.py`, `~/mac_battery.py`, `~/m89_spec.py`. Commit early, push early.

## Result

- **Gate:** final Harbor `radiance-mac` PASS, digest **`c21737c5cedddb0f`** on this worktree (branch `night/91c-decode-step-cost-final` pushed to `fork`, **not merged** into `mac/metal`).
- **Point 1 (WIP rows):** all five dense/ggml Metal rows are **kept and proved live**, not table-only. Committed `docs/reports/91c-decode-profile.md` (new) gives per-step profile call deltas on the final build: spec ON q=6 verify step / spec OFF 1-row ctx-2337 → `kv_store` 46/40, `fill_bf16` 43/40, `fill_f32` 4/2, `gather_rows` 2/1, `mhc_contract` 3/0, `qsa_tail_store` 3/3, `rope_table` 8/6, `qsa_work` 3/3 calls, every row at `site dev` (Metal device event pairs). A trial build that deleted the five moved them to `libref` host fallbacks and cost ~4 tok/s (`c91_batt7` doc 30.9 tok/s vs restored `c91_batt9` **34.86 tok/s**, byte-identical battery); so each kept symbol's probe is the per-step profile count (plus deletion A/B).
- **Point 2 (target ≥40):** **NOT met** — best quiet doc 2337 spec ON decode **34.86 tok/s** (`predicted_ms` 3671.542 / 128; `c91_batt9` quiet window 2026-12-21T23:22:11Z→23:23:02Z, TF `tensorfold:requests_running` **0** at both ends). Prefill **257.5 tok/s** (`prompt_ms` 9075.277 ⇒ 2337/9.0753s, ≥242); code 128 **49.57 tok/s** (`predicted_ms` 2582.187, ≥33); all six battery contents byte-identical to `m90_battery.json`; 29×37 quiet: warm `prompt_ms` **210.4** (first cold battery request 2031.2; ≈197 within 7 %, decode 25.94 tok/s). Metal `advance` kernel (added `core/sched/advance_metal.mm`, hook in `core/sched/advance.cpp`, compiled via `core/CMakeLists.txt`) bought +0.5 tok/s (91b 34.34→34.86); attempted warp-per-output MoE was slower and inexact (`MOE_CHECK bad=251`) and was reverted to the old MoE body before final builds. Remaining lever: `moe_gemm_ggml` 19.92 ms/80 calls + ~1593 launches/step dispatch gap; prefill of 11k also regressed vs 91b under same box (below).
- **Long-context quiet:** `long4k` 5414→2048 prefill **338.57 tok/s** / decode **35.38 tok/s** (wall 73.94 s); 11k turn1 **276.46 tok/s** (39.86 s) / turn2 `cache_n=10992` **0.59 s** (window start 2026-12-21T23:34:06Z, end 23:37:18Z, TF requests_running **0** both ends; 91b: 340.4 / 35.18; 292.62 / 0.6 s).
- **Point 3 (rec85):** exact filtered command and output, word for word: `cd ~/ai/src/radiance-mac && ./build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture /Users/hlabs1/rec85.rkb --op gemm_nt_ggml --op moe_gemm_ggml --max-cases 0` → `456 case(s) ran inside guarded allocations, 0 wrote outside one` / **`912 checked, 912 passed, 0 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 4.054e-04`**. This supersedes the stale 1368 figure: that fixture has 456 filtered cases × 2 libraries (`libr4d`+`libref`), no 1368-count command exists on it (91's figure came from a larger old fixture).
- **Point 4 (kbench attn_sparse_sink M=2..7):** added `ds41_attn_sparse_sink_d512_bf16` and `ref_attn_sparse_sink` to `data/kbench_rows/kbench_rows_kernels_{libr4d,libref}.txt`. Recorded fixtures `~/rec91c_attn_m3.rkb`, `m5`, `m6`, `m7` from `~/ai/models/radiance-ds41/ds41.skeleton.rad` with `./build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref -m ~/ai/models/radiance-ds41/ds41.skeleton.rad --record /tmp/rec_attn_m<N>.rkb --op attn_sparse_sink --max-tok N --max-ctx N --max-cases 0`; replaying the four (`--fixture ...m3.rkb --fixture ...m5.rkb --fixture ...m6.rkb --fixture ...m7.rkb --op attn_sparse_sink --max-cases 0`) gives **`1238 checked, 1238 passed, 0 failed, 0 skipped, 0 diverged, 0 capped, 34 vacuous. worst rel_l2 = 4.184e-05`** across M=1..7 exact. Existing `rec74` 30 checked/29 passed (known pre-existing `mhc_mix` hc=8), `rec74 --op index_topk --op index_candidates` 6/6 exact, `rows_ggml` 16/16 worst 1.824e-06.
- **Points 4/6 (profile report + risk notes):** `docs/reports/91c-decode-profile.md` contains (a) spec OFF 1-row table at ctx 2337, (b) spec ON q=6 verify-step table, (c) raw dump paths Mac `~/m91/c91c_specoff_prof_r2.log`/`c91c_specon_prof_r2.log` and host `/home/don/.hermes/cache/scratch/m91c/` same names, (d) reconciliation of 91's 20.23/10.71 vs 91b 5.50/6.37 (same call counts; `gg_warr`/`gg_g8` batching + bitonic index + profiled-run sync variance; adjacent-dump positive-row delta authoritative; 91c rerun 9.20/6.97), (e) negative durations are Metal `GPUEndTime` re-reads of completed event pairs, excluded from positive sums. `g_g8` flush-on-stream-change selftest arm `g8_stream_flush_case` added in `libr4d/r4d_selftest.cpp` (called for `gemm_nt_ggml_qk256_gemv`; A output compared byte-for-byte against n<8 flush, B checked written); `mhc_mix` split arm condition is stated here and commented at its gate in `libr4d/r4d_ds41_attn_metal.mm`: it engages iff `a->scratch && a->scratch_bytes >= rows*chunks*(mix+1)*4` **and** `mspan(a->scratch)` resolves to a Metal buffer; otherwise the fused kernel runs — it cannot engage silently.
- **Point 5/7 (scope):** `git diff mac/metal..HEAD` touches exactly the bounded files plus `core/sched/advance_metal.mm` (new), `core/sched/advance.cpp`, `core/CMakeLists.txt` — added because slice 91c needed a Metal advance dispatch point at ACCEPT (task Required work lever 1); `core/sched/advance.cpp` is the dispatch hook and `core/CMakeLists.txt` compiles the `.mm` under `RAD_WITH_METAL`. No `PH_AHEAD`/`RADIANCE_PHASE_EVERY` and no static tab cache in the diff; `tasks/91-decode-step-cost.md`/`tasks/91b...` are base-branch ancestry, not edits.
