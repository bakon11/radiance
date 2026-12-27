# 92c — Decode verify close-out: guard the gg_xf_convert edge, prove the qsplit kernel ran, move ≥40 on

**Status:** merged — review **merge** (`2026-12-22T13-56-26-714Z-night-92c-decode-closeout-1797945774831.json`), `mac/metal` = `1331d134`; Harbor gate PASS digest `e2eb636ed730e20b` on docs commit `215cd791` (prior PASS `e12c95f1d919dc43` on code+docs `5b8c0631`, `3be47f380543fa1d` on docs `da2f9d9f`).
**Size:** M · **Base:** `night/92b-decode-verify-step-fixes` @ `0a02abd1` · **Branch:** `night/92c-decode-closeout` · **Do NOT merge into `mac/metal`**.

## Why

92b passed its gate (`a891689f229a700d`, tip `0a02abd1`: doc decode **36.40** n/ms, prefill 257.46, code 51.86, 29×37 same 2 steps + ~30.5 ms/step table, rec78 kbench 80/80, dead `rad_step_advance_metal` deleted) and was **rejected** by the merge reviewer:
`/home/don/llms/research/harbor/.harbor/reviews/2026-12-22T10-23-57-564Z-night-92b-decode-verify-step-fixes-1797934211491.json`

The reviewer's points, quoted:

1. **Scope / deliverable.** "it misses the primary acceptance gate: doc 2337 spec-ON quiet decode is **36.40 n/ms** (`128/3516.2935 ms`) against required **≥40 n/ms**."
2. **Would a maintainer merge — no.** "The retained `gg_xf_convert` + `gg_moe_f_bf16` path only moves 35.99→36.40, still 3.6 n/ms short; exact paired `gg_warr2` was slower (35.69) and reverted, while the non-exact 40.36/41.76 leads drift content. The 29×37 table does answer the step-count question (same 2 steps, ~30.5 ms/step extra), but its median is 40.89 n/ms vs ≥190."
3. **Edge risk.** "`gg_xf_convert` uses `(int)(AR * K)` for dispatch and sizes `need` from unchecked shape/stride arithmetic while `AR`/`K` may reach `0x7fffffff`, so very large batches can overflow the grid/size calculation and are untested."
4. **Dishonesty (minor).** "Objective 3's 'MET' is inferred from `rec78` geometry plus the `rows<=16 && width>1024` gate; the coverage ratchet names only `mhc_mix_bf16`/`ref_mhc_mix`, so the command output does not directly show `ds_mhc_mix_part_q` ran."

**This is a close-out slice: no perf target.** The ≥40 n/ms target is moved on to slice 94 — do not chase it here; do not regress.

## Objective

1. **Guard the `gg_xf_convert` edge** (`libr4d/r4d_ds41_ggml_metal.mm` ~L451–467, `libr4d/r4d_ds41_ggml.metal` L2127): 64-bit `need` / `AR * K` with an explicit overflow check before the buffer sizing and before the `(int)` cast of the dispatch grid; behave as before for real shapes. A test (selftest arm or a small host check) that the guard catches the boundary.
2. **Make the qsplit-run evidence direct**: the kbench/coverage output names `ds_mhc_mix_part_q` (e.g. a coverage entry/ratchet naming it, or a probe that fails without that kernel); quote the command and its output in the Result.
3. **Result restated cleanly**: convention table (column A `predicted_n/predicted_ms` primary, field second), ≥40 marked "NOT met — moved to slice 94", every "met" claim tied to its command/row.

## Acceptance

- `gg_xf_convert` edge fixed in code + a test/check that fails without the guard (command + output in Result).
- A command whose output names `ds_mhc_mix_part_q` and shows it ran on the decode path (paste it).
- No regression: doc decode ≥ 36.40 n/ms, prefill ≥ 257.2, code ≥ 51.8; battery six contents byte-identical to `m90_battery.json`.
- kbench: rec78 80/80, rec74 (hc=8 pre-existing failure noted), `--op index_topk --op index_candidates` 6/6, `rows_ggml.rkb --all-rows --max-cases 1`, `attn_sparse_sink` M=1..7.
- Every number quiet (`tensorfold:requests_running` 0 at start/end, timestamps); no new unused symbols; no new dead code.
- Harbor gate PASS; branch pushed (`GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh`); `## Result`; one `MEMORY.md` line; **no merge**.

## Files (bounded)

- `libr4d/r4d_ds41_*.metal`, `libr4d/r4d_ds41_*_metal.mm`, `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_plugin.h`, `libr4d/r4d_selftest.cpp`
- `core/sched/*.cpp`, `core/sched/*.h` (only if the guard needs it)
- `data/kbench_rows/*`, `docs/reports/92c-decode-closeout.md`, `tasks/92c-decode-closeout.md`, `MEMORY.md`

## Ops notes

- **Slice 93 (prefill) owns the Mac until the parent writes `/home/don/.hermes/cache/scratch/mac_free_93b` and `/home/don/.hermes/cache/scratch/gate92c-pre.json`** — do not start a Mac build or `:8020` serve before BOTH exist; the shared Mac build dir (`~/ai/src/radiance-mac`, rsync --delete) and `:8020` are 93's.
- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree.
- **TF :8000 live at `--context 307200` (~316 GiB wired) — never stop or restart it.** Serve only on `:8020`, and **up only for each bench, killed right after** (a resident serve makes TF refuse requests with 503 under memory pressure).
- Quiet rule: `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 at start and end; timestamps in Result.
- Scratch: `/home/don/.hermes/cache/scratch/` (`m90/`, `m91/`, `m92/`), Mac `~/m91/`, `~/mac_battery.py`. Commit early, push early.

## Result

- **Baseline gate:** `/home/don/.hermes/cache/scratch/gate92c-pre.json` verdict `pass`, digest `88a557b248ced157` (`2026-12-22T11:55:04.186Z`, `build-host`/`build-mac`/`smoke-mac` passed); read before first edit/Mac build; waited for `mac_free_93b`.
- **Code commits:** `e1b03556` (extent/grid guard, Metal trace naming `ds_mhc_mix_part_q`, host boundary check), `aca6a3fe` (slim `__int128` guard, grid check before buffer sizing).
- **Final Harbor gate:** `gate92c-final.json` PASS digest `e12c95f1d919dc43` (`2026-12-22T12:53:22.308Z`, 31.5 s; `build-host`/`build-mac`/`smoke-mac` passed) on commit `5b8c0631` (code+report/Result/MEMORY); re-run on docs commit `da2f9d9f` PASS digest `3be47f380543fa1d` (`2026-12-22T12:54:41.073Z`, 26.3 s; `gate92c-final2.json`), final tip `215cd791` PASS digest `e2eb636ed730e20b` (`2026-12-22T12:55:35.812Z`, 34.5 s; `gate92c-final3.json`); no merge into `mac/metal`.
- **Close-out result (no perf target; convention column A = `predicted_n/predicted_ms × 1000` primary, field `predicted_per_second` second):**
  - doc 2337 spec-ON quiet decode **36.413 n/ms** (`128 / 3515.229 ms`; field 36.1285) — **≥40 NOT met — moved to slice 94** (no regression vs 92b 36.40).
  - prefill **257.7695 n/ms** (`2337 / 9066.2397 ms`) — ≥257.2 met.
  - code **51.8999 n/ms** (`128 / 2466.2858 ms`; field 51.4944) — ≥51.8 met.
  - Quiet window `2026-12-22T12:45:17Z` → `2026-12-22T12:45:45Z`; `tensorfold:requests_running` 0 at start and end (TF `:8000` live, never restarted); `:8020` killed by battery script at end, `lsof` no listener; JSON Mac `~/m92/s92c_final11_battery.json` = scratch `m92c/final_battery.json`. All six contents byte-identical to `m90_battery.json` (`m92b/m90_ref.json`) and `s92b_final_battery.json`; draft doc 215/84, code 160/96.
  - Memory note: first clean-build runs started with `already held` 326.96 GiB (312 GiB active file cache from slice 93's reads) and doc prefill 16.3 s; a transient 220 GiB anonymous touch (TF quiet 0, no serve) demoted it; final serve started `already held` 152.88 GiB / elastic 331.94 GiB (92b: 169.42 / 315.40), then the battery above.
- **`gg_xf_convert` edge fixed + boundary check** (`libr4d/r4d_plugin.h`, `libr4d/r4d_ds41_ggml_metal.mm`, `data/kbench_rows/xf_guard_check.cpp`). Command from `~/ai/src/radiance-mac`: `clang++ -std=c++17 -O2 -I abi data/kbench_rows/xf_guard_check.cpp -o ~/xf_guard_check && ~/xf_guard_check build/radiance_home/kernels/libr4d.so` → `guard_rc=0`:
  ```
  AR*K over int grid           AR=2147483647 K=256 x_ld=256 -> rc=-1 (shape this kernel does not serve) ok
  f32 need over 64 bits        AR=3 K=256 x_ld=1152921504606846976 -> rc=-1 (shape this kernel does not serve) ok
  AR*K at the int grid edge    AR=8388607 K=256 x_ld=256 -> rc=-4 (non-contiguous operand where contiguity is required) ok
  need at the 64-bit edge      AR=3 K=256 x_ld=1152921504606846847 -> rc=-4 (non-contiguous operand where contiguity is required) ok
  xf_guard_check: all boundary cases ok
  ```
  Without the guard the two overflow cases fall through to `metal_slice` and return `RAD_E_STRIDE (-4)`, so the check fails; output copy `m92c/xf_guard_final.out`.
- **Direct qsplit evidence:** `RAD_R4D_TRACE=1 ./build/bin/rad-kbench --home build/radiance_home --fixture ~/rec78.rkb --no-ref --max-cases 0 --coverage data/kbench_rows > /tmp/rec78_final.out 2> /tmp/rec78_final.err` (in `~/ai/src/radiance-mac`) → `80 checked, 80 passed, 0 failed … worst rel_l2 = 4.418e-05`; stderr has **40** `ds_mhc_mix_part_q` lines and **0** plain `ds_mhc_mix_part` lines:
  ```
   8 [libr4d metal] mhc_mix: ds_mhc_mix_part_q grid=1600 x 1 tg=32
   8 [libr4d metal] mhc_mix: ds_mhc_mix_part_q grid=200 x 1 tg=32
   8 [libr4d metal] mhc_mix: ds_mhc_mix_part_q grid=3200 x 1 tg=32
   8 [libr4d metal] mhc_mix: ds_mhc_mix_part_q grid=400 x 1 tg=32
   8 [libr4d metal] mhc_mix: ds_mhc_mix_part_q grid=800 x 1 tg=32
  ```
  Copies `m92c/rec78_trace.out`, `m92c/rec78_trace.err`; trace name comes from `kPipeNames[P_MIX_PART_Q]` in `mrun`.
- **kbench final build (Mac):** rec74 `--fixture ~/rec74.rkb --max-cases 0` → 30/29/1 with pre-existing `mhc_mix M=2 n=4 hc=8 … host ref_mhc_mix rel=1.055e-08 FAIL (exact)` + x2 scratch out-of-bounds; index `--fixture ~/rec74.rkb --op index_topk --op index_candidates --max-cases 0` → 6/6 worst 0; `~/rows_ggml.rkb --all-rows --max-cases 1` → 22/22 worst 1.824e-06; attn `~/rec91c_attn_m3/5/6/7.rkb --op attn_sparse_sink --max-cases 0` → 1238/1238, 34 vacuous, worst 4.184e-05; rec78 (above) 80/80. Copy `m92c/kbench_final.out`.
- Detailed report: `docs/reports/92c-decode-closeout.md`; no merge.
