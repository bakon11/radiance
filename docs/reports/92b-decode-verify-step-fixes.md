# 92b — Decode verify: exact order, 29×37 step proof, qsplit probe

**Branch:** `night/92b-decode-verify-step-fixes` (base `night/92-decode-verify-step` @ `ef0a4702`; not merged into `mac/metal`).
**Code commit:** `cede6c08` (MoE float-x preconvert + rec78 qsplit kbench fixture); `2c816e95` (deleted callerless Metal advance).
**Baseline gate:** `gate92b-pre.json` PASS digest `a0c2a33af210ed32` (read before first edit/Mac build).
**Final Harbor gate:** `gate92b-final.json` PASS digest `481dc67c05701f23` on code commit `cede6c08` (`2026-12-22T10:01:31.128Z`, 26.6 s, `build-host`/`build-mac`/`smoke-mac`). Re-run on the docs commit `9b9d9334` after committing this report/Result/MEMORY: PASS digest `c881428ba75f37d1` (`2026-12-22T10:07:25.633Z`, 26.2 s; a first retry `5e70b832d9e09599` failed on a flaky `sched_test`, passed standalone and on rerun). Docs-only commit follows.

## Outcome

- **doc 2337 spec-ON quiet decode: 36.40 n/ms (column A; field 36.1176) — target ≥40 NOT met.**
  `doc predicted_n 128 / predicted_ms 3516.2935`; draft 215 / accepted 84. Baseline 92 was 35.99 (128/3557.042).
- **Prefill 257.4558 n/ms** (`prompt_n 2337 / prompt_ms 9077.2847`) — ≥242 met.
  **Code decode 51.86 n/ms** (`predicted_n 128 / predicted_ms 2468.1149`, field 51.4563) — ≥33 met.
- **Battery:** all six contents byte-identical to `m90_battery.json` (`~/m90_battery.json`, copied to `m92b/m90_ref.json`).
- **29×37:** median ≥190 **NOT met**; the fast-vs-slow table below proves the cause is **~30.5 ms extra per step**, not an extra step (step counts identical).
- **kbench qsplit row:** `data/kbench_rows/rec78.rkb` (40 `mhc_mix` cases `n=5120 hc=4 M=1,2,4,8,16`) added with ratchet files `kbench_rows_rec78_libr4d.txt` (`mhc_mix_bf16`) and `kbench_rows_rec78_libref.txt` (`ref_mhc_mix`) — 80 checked/80 passed; the `M=2..16, width=5120` cases take `ds_mhc_mix_part_q` (`rows<=16 && width>1024`).
- **No dead code:** `core/sched/advance_metal.mm` and `rad_step_advance_metal` deleted in `2c816e95`; host `core/sched/advance.cpp` retained. No new unused symbols; new MoE kernels are exercised by `rows_ggml.rkb` rows `moe_gemm_ggml_qk256_gemv` / `_qk32_gemv` (22/22 pass).

## Convention

**Column A (primary): n/ms = predicted_n / predicted_ms × 1000**; prefill = `prompt_n / prompt_ms × 1000`.
**Second (field): `predicted_per_second`** (or `prompt_per_second`); never mixed with column A.

## Quiet final battery

Window `2026-12-22T09:57:28Z` → `2026-12-22T09:57:59Z`; `tensorfold:requests_running` 0 at start and end (TF `:8000` live, never restarted); `:8020` killed `09:58:00Z` (no listener). JSON: Mac `~/m92/s92b_final_battery.json` (copied `m92b/s92b_final_battery.json`).

| content | predicted_n / predicted_ms | A n/ms | field | content match |
|---|---|---|---|---|
| doc (prompt 2337 / 9077.2847 ms, A 257.4558) | 128 / 3516.2935 | 36.40 | 36.1176 | IDENTICAL |
| code | 128 / 2468.1149 | 51.86 | 51.4563 | IDENTICAL |
| haiku | 23 / 1164.2637 | 19.75 | 18.8961 | IDENTICAL |
| 17x23 | 8 / 150.1298 | 53.29 | 46.6263 | IDENTICAL |
| hello | 8 / 302.1206 | 26.48 | 23.1696 | IDENTICAL |
| 29x37 | 3 / 73.3172 | 40.92 | 27.2787 | IDENTICAL |

`draft` final: doc 215/84, code 160/96 (same as 92 baseline, so same 44-step doc schedule).

## What changed (code commit `cede6c08`)

- `libr4d/r4d_ds41_ggml.metal`: `gg_dot_group_f` / `gg_dot_f` / `gg_dot_type_f` (same scalar `(block, unit, group)` chain as `gg_dot`), `gg_moe_f_bf16` (MoE decode using f32 x), `gg_xf_convert` (bf16→f32 x preconvert).
- `libr4d/r4d_ds41_ggml_metal.mm`: per-stream `GgXfBuf` scratch, `g_pipe_moe_f`/`g_pipe_xf`; scalar `gg_moe_m` path converts `AR×K` x once per MoE call, then dispatches `gg_moe_f_bf16`. Exactness: all six battery contents byte-identical, `rows_ggml.rkb` 22/22 worst rel_l2 1.824e-06 (includes `moe_gemm_ggml_qk256_gemv`/`_qk32_gemv` rows, so the probe exercises the new kernels).

## Pairing investigation (exact + fast contradiction measured)

- Rebuilt an exact paired-column `gg_warr2` (`gg_warr2_row`, x decoded once per `t` and used for both weight columns, same per-lane chain/reduction as `gg_warr_row`, 2 output columns per warp; mini order matched `0/6144`). Quiet battery `2026-12-22T09:55:25Z` → `09:55:57Z` (TF 0 both ends): doc `128/3586.8 ms` = **35.69 n/ms**, all six contents **IDENTICAL** to m90 → exact ordering is possible, but per-step ~81.5 ms vs baseline ~80.8 ms; the pairing is slower (register/occupancy), not a ≥40 path.
- Previous non-exact leads (92): `fpg` 40.36 / `s92b` per-G safe 41.76 both hit throughput only with divergent content (91/34 or 88/34 accepted; 37/34 steps), not bit-identical; `gg_warr2` was reverted after this measurement (no retained diff).
- `gg_mvb` M2..6 existing exact-order kernel was dispatched with its active-thread count (`NGW/4`) and measured way slower (doc 12578.6 ms, wrong selection) — reverted immediately; not retained.

## 29×37 — fast vs slow (quiet, instrumented metrics)

Window `2026-12-22T09:58:19Z` → `2026-12-22T09:58:31Z`; `tensorfold:requests_running` 0 at start and end; `:8020` killed `09:58:32Z` (no listener). Command `python3 ~/m92/st29met.py` (8 requests, output `~/m92/s29final_out.txt`). Every run metrics delta: `engine_steps_decode_total=1`, `engine_steps_ahead_total=1`, `engine_steps_total=2`, `draft_accepted_total=1`; `draft_n=5`, `draft_n_accepted=1`, `predicted_n=3`.

| run | predicted_ms | steps total | draft/accepted | ms/step (pred_ms / steps) |
|---|---|---|---|---|
| 1 | 73.33 | 2 | 5/1 | 36.67 |
| 2 | **12.36** | 2 | 5/1 | **6.18** |
| 3 | 73.29 | 2 | 5/1 | 36.65 |
| 4 | 73.36 | 2 | 5/1 | 36.68 |
| 5 | 73.40 | 2 | 5/1 | 36.70 |
| 6 | 73.40 | 2 | 5/1 | 36.70 |
| 7 | 73.35 | 2 | 5/1 | 36.68 |
| 8 | 73.35 | 2 | 5/1 | 36.68 |

Slow runs (7/8) median `73.35 ms` → `36.68 ms/step`, A **40.89 n/ms**, vs m90 `15.248 ms` (196.75). Fast run `12.36 ms` → `6.18 ms/step`. **Answer: not an extra spec step — both runs take `engine_steps_total=2` (1 decode + 1 ahead); the slow path spends ~30.5 ms extra per step** (`(73.35-12.36)/2 = 30.5 ms/step`, `~5×` m90). Root cause remains tiny-ctx spec/hybrid scheduling; not fixed.

## kbench (Mac, libref oracle, quiet, no `:8020` serve)

Build worktree synced via `scripts/mac/mac-build.sh` (all targets 100%). Commands from `~/ai/src/radiance-mac`:

- qsplit row: `./build/bin/rad-kbench --home build/radiance_home --fixture data/kbench_rows/rec78.rkb --no-ref --max-cases 0 --coverage data/kbench_rows` → **80 checked, 80 passed, 0 failed**, worst `rel_l2=4.418e-05`; 40 cases `mhc_mix n=5120 hc=4 M=1,2,4,8,16`; coverage `data/kbench_rows/kbench_rows_rec78_libr4d.txt` reaches `mhc_mix_bf16` (libref twin `ref_mhc_mix`). `ds_mhc_mix_part_q` taken for `M=2..16` (`rows<=16 && width=5120>1024`).
- rec74: `./build/bin/rad-kbench --home build/radiance_home --fixture ~/rec74.rkb --max-cases 0` → 30 checked / 29 passed / 1 failed; pre-existing `mhc_mix hc=8` host exact mismatch (rel `1.055e-08`), plus pre-existing out-of-bounds warning x2; device rows pass.
- index: `./build/bin/rad-kbench --home build/radiance_home --fixture ~/rec74.rkb --op index_topk --op index_candidates --max-cases 0` → **6 checked / 6 passed** exact worst 0.
- rows_ggml: `./build/bin/rad-kbench --home build/radiance_home --fixture ~/rows_ggml.rkb --all-rows --max-cases 1` → **22 checked / 22 passed**, worst `1.824e-06`; coverage reaches 14 libr4d rows incl `moe_gemm_ggml_qk256_gemv`, `moe_gemm_ggml_qk32_gemv` (new MoE xf kernels probe).
- attn M=1..7 fixtures (`~/rec91c_attn_m3/5/6/7.rkb`, `--op attn_sparse_sink --max-cases 0`): 236/334/334/334 checked = **1238/1238 passed**, 34 vacuous, worst `4.184e-05`.

## Mac / TF state

`:8020` serve killed immediately after each batch (final kill `09:58:32Z`); TensorFold `:8000` live at `--context 307200` (never stopped/restarted). Mac is free for slice 93.
