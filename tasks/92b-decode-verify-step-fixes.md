# 92b — Decode verify: hit ≥ 40 with a bit-exact order, prove the 29×37 cause, probe the new kernel

**Status:** blocked — merge review verdict **reject** (2026-12-22, `2026-12-22T10-23-57-564Z-night-92b-decode-verify-step-fixes-1797934211491.json`); gate `a891689f229a700d` PASS; close-out in `92c-decode-closeout`.
**Size:** L · **Base:** `night/92-decode-verify-step` @ `633c3280` · **Branch:** `night/92b-decode-verify-step-fixes` · **Do NOT merge into `mac/metal`**.

## Why

92 passed its gate (`feb6e514bbd0c286`, tip `633c3280`) and was **rejected** by the merge reviewer.
Review JSON: `/home/don/llms/research/harbor/.harbor/reviews/2026-12-22T07-05-36-254Z-night-92-decode-verify-step-1797922750707.json`.
The retained work stands (decode 34.47 → 35.99 n/ms, code 48.34 → 51.29, prefill 257.23, six battery contents
byte-identical to `m90_battery.json`; `ds_mhc_mix_part_q` qsplit, host advance path). The reviewer's points, quoted:

1. **Scope — clean files, missed deliverable.** "doc 2337 spec-ON decode is 35.99 n/ms against the required ≥40,
   and 29×37 median is 40.50 n/ms against ≥190/m90 196.75. Both objectives are reported NOT met."
2. **Half-done.** "the 29×37 acceptance ('median ≥190 or root cause fixed & stated') is also not reached: the
   Result says 'stated, not fixed' and the 'bimodal tiny-ctx spec step scheduling' label is a hypothesis with no
   29×37 step count/timings behind it. Identical `draft_n 5 / accepted 1` totals do not prove equal step counts,
   so the task's own question (extra step vs extra ~30 ms/step) is still unanswered. The retired
   `rad_step_advance_metal` is left compiled and now callerless."
3. **Missing probe.** "What's missing is a kbench probe for the new kernel itself — they admit no row matched it,
   so exactness rests only on the end-to-end battery."
5. **Stretched accounting.** "lists 'new kernel has a probe' as met while stating no kbench row exercises it, and
   'no new unused symbols' as met while abandoning the already-merged Metal advance kernel in tree."

## Objective

1. **doc 2337 spec ON quiet decode ≥ 40 n/ms**, byte-identical battery, on top of 92's 35.99.
   Highest-value lead already measured in 92: paired-row dense verify (`gg_warr2` / `gg_g82`, two output rows
   sharing x conversion) hit **40.36 n/ms (3171.155 ms)** but fast-math reassociation changed the greedy content.
   Make the pairing **bit-identical** to `gg_warr_row` — same per-lane chain order and the same reduction tree
   (`#pragma clang fp contract(off)`, or an ordering you can prove bit-equal) — then it is the 40+ path.
   TF's `mv_mma.metal` is the model for a provable order: "bit-equal to scalar mv (32 K%32 chains, then 5-step
   tree)", `#pragma clang fp contract(off)`. Any other lever that measures is welcome; keep the diff minimal.
2. **29×37 answered with numbers:** give the per-run **step count** and **per-step ms** of a fast run (≤ 13 ms)
   vs a slow run (~74 ms) — is it one extra spec step, or ~30 ms extra per step? Fix if the cause is found
   (median ≥ 190 n/ms); otherwise state the reason with the table behind it. Do not regress 2337 while fixing it.
3. **kbench row for `ds_mhc_mix_part_q`** (width > 1024, the decode path the model takes), passing; list the
   command and result in the Result.
4. **No dead code:** delete `rad_step_advance_metal` and its Metal kernel (callerless since 92) or keep it called;
   no "met" claims without the command/row that proves them.

## Acceptance

- doc 2337 spec ON quiet decode **≥ 40 n/ms** (column A `predicted_n/predicted_ms` primary), prefill ≥ 242, code ≥ 33; battery six contents byte-identical to `m90_battery.json`.
- 29×37: median **≥ 190 n/ms** (≥ 3 quiet runs, draft stats noted) **or** the fast-vs-slow step-count / per-step-ms table proving which cause; answer one way or the other.
- kbench exact: rec74, `--op index_topk --op index_candidates` 6/6, `rows_ggml.rkb --all-rows`, `attn_sparse_sink` M=1..7, **plus a row that exercises `ds_mhc_mix_part_q`** (hc=8 pre-existing failure noted).
- Every number quiet (`tensorfold:requests_running` 0 at start/end, timestamps) + convention table (column A primary, field second).
- No new unused symbols; any new kernel has a probe that needs it.
- Harbor gate PASS; branch pushed (`GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh`); `## Result`; one `MEMORY.md` line; **no merge**.

## Files (bounded)

- `libr4d/r4d_ds41_*.metal`, `libr4d/r4d_ds41_*_metal.mm`, `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_plugin.h`, `libr4d/r4d_selftest.cpp`
- `core/sched/advance_metal.mm`, `core/sched/advance.cpp`, `core/engine_draft.cpp` (only if the 29×37 step-count cause is there), `core/sched/*.h` (only if needed)
- `data/kbench_rows/*`, `docs/reports/92b-decode-verify-step-fixes.md`, `tasks/92b-decode-verify-step-fixes.md`, `MEMORY.md`

## Ops notes

- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree. Serve/bench only on `:8020`, one at a time, **short windows — bring the serve up for a bench and kill it right after each batch**: while a serve is up, TF (306 GiB wired) hits macOS memory pressure and answers **503** to real clients (`~/ai/logs/tensorfold.err.log`: `memory pressure: critical: new requests are refused with 503`).
- **TF :8000 live at `--context 307200` (16 slots, ~316 GiB wired of 512) — never stop or restart it.** No other engine resident (`:8011` down — leave it).
- Quiet rule: `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 at start and end; timestamps in Result.
- Parent is running the baseline gate: `/home/don/.hermes/cache/scratch/gate92b-pre.json` — read `verdict`/`digest` before the first edit or Mac build.
- Scratch: `/home/don/.hermes/cache/scratch/` (`m90/`, `m91/`, `m92/`), Mac `~/m91/`, `~/mac_battery.py`. Commit early, push early.
- TF kernel notes (read-only reference): `docs/reports/tf-metal-kernel-notes.md` on `night/93-prefill-compute-2` (`eedece07`); TF source on the Mac `~/ai/tools/TensorFold-src/zig/kernels/metal/deepseek_v41/` (esp. `mv_mma.metal`, `tfq6_dec_merged.metal`, `tfq6_dec_1sg.metal`).

## Result

**Gate / tree.** Baseline `gate92b-pre.json` verdict `pass` digest `a0c2a33af210ed32`; final Harbor `verify.ts --recipe radiance-mac` **PASS** digest **`481dc67c05701f23`** (started `2026-12-22T10:01:31.128Z`, 26.6 s, `build-host`/`build-mac`/`smoke-mac`) on code commit `cede6c08`; rerun on docs commit `9b9d9334`: **PASS** digest **`c881428ba75f37d1`** (started `2026-12-22T10:07:25.633Z`, 26.2 s; first retry `5e70b832d9e09599` failed on flaky `sched_test`, standalone pass 0.55 s and rerun pass). Docs-only commit follows (unchanged code tree). Branch `night/92b-decode-verify-step-fixes` pushed to `fork`, **not merged** into `mac/metal`. Commit `2c816e95` deleted `core/sched/advance_metal.mm` + `rad_step_advance_metal`; host `core/sched/advance.cpp` retained.

**Objective 1 — doc 2337 spec ON decode ≥40 n/ms + byte-identical battery: TARGET NOT MET.** Final quiet window `2026-12-22T09:57:28Z`→`09:57:59Z` (TF `requests_running` 0 at both ends, `:8020` killed `09:58:00Z`, `s92b_final_battery.json`): doc **128 / 3516.2935 ms → 36.40 n/ms column A** (field `predicted_per_second` 36.1176; convention: A = `predicted_n/predicted_ms×1000` primary, field second), prefill **2337 / 9077.2847 ms → 257.4558 n/ms** (≥242 met), code **128 / 2468.1149 ms → 51.86 n/ms** (≥33 met); draft doc 215/84, code 160/96. Six contents byte-identical to `~/m90_battery.json` (all `IDENTICAL`). Retained change (`cede6c08`): exact MoE float-x preconvert (`gg_xf_convert` + `gg_moe_f_bf16`; battery identical, `rows_ggml.rkb --all-rows --max-cases 1` **22/22**, worst `1.824e-06`, includes `moe_gemm_ggml_qk256/32_gemv` rows so new kernels are probed). Paired-row exact test (`2026-12-22T09:55:25Z`→`09:55:57Z`, TF 0): `gg_warr2` doc `3586.8 ms` = 35.69 n/ms, all six contents IDENTICAL; slower than 80.8 ms/step baseline, **reverted**. Non-exact paired leads (92 `fpg` 40.36 / per-G safe 41.76) were throughput-only with content drift (37/34 steps), not bit-identical.

**Objective 2 — 29×37 median ≥190 or root-cause table: MEDIAN NOT MET; CAUSE PROVED.** Quiet window `2026-12-22T09:58:19Z`→`09:58:31Z` (TF 0 both ends, `:8020` killed `09:58:32Z`, `python3 ~/m92/st29met.py`): 8 runs `predicted_ms` 73.33, **12.36**, 73.29, 73.36, 73.40, 73.40, 73.35, 73.35. Every run metrics delta `engine_steps_decode_total=1`, `engine_steps_ahead_total=1`, `engine_steps_total=2`, `draft_accepted_total=1`; `draft_n=5`, `accepted=1`, `predicted_n=3`. Slow median `73.35 ms` = `36.68 ms/step` → **40.89 n/ms** (field 27.28) vs m90 `15.248 ms` (196.75); fast `12.36 ms` = `6.18 ms/step`. **Cause: same step count (2 = 1 decode + 1 ahead) both ways; slow path costs ~30.5 ms extra per step** (`(73.35-12.36)/2`), not an extra spec step; root cause still tiny-ctx spec/hybrid scheduling, unfixed.

**Objective 3 — kbench row for `ds_mhc_mix_part_q` (width>1024, decode): MET.** Added `data/kbench_rows/rec78.rkb` (40 `mhc_mix` cases `n=5120 hc=4 M=1,2,4,8,16`; `M=2..16` take qsplit `rows<=16 && width>1024`) + ratchets `kbench_rows_rec78_libr4d.txt` (`mhc_mix_bf16`) / `_libref.txt` (`ref_mhc_mix`). Mac command `./build/bin/rad-kbench --home build/radiance_home --fixture data/kbench_rows/rec78.rkb --no-ref --max-cases 0 --coverage data/kbench_rows` → **80 checked / 80 passed / 0 failed**, worst `4.418e-05`. Other kbench: rec74 **30 checked/29 passed/1 failed** (pre-existing `mhc_mix hc=8` host exact rel `1.055e-08` + pre-existing scratch out-of-bounds warning x2); rec74 `--op index_topk --op index_candidates` **6/6** exact; `rows_ggml.rkb --all-rows --max-cases 1` **22/22**; attn fixtures m3,m5,m6,m7 `--op attn_sparse_sink` **1238/1238**, 34 vacuous, worst `4.184e-05`.

**Objective 4 — no dead code / honest claims: MET.** `rad_step_advance_metal`/file deleted (`2c816e95`); no new unused symbols; both new MoE kernels probed by `rows_ggml.rkb` 22/22. Full numbers/tables in `docs/reports/92b-decode-verify-step-fixes.md`. Mac `:8020` killed (no listener), TF `:8000` live at `--context 307200` never restarted; **Mac is free for slice 93**.
