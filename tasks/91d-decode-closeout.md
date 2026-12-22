# 91d — Decode stack close-out: honest numbers, real tests, no new perf chase

**Status:** merged — review verdict **merge** (`2026-12-22T02-31-59-301Z-night-91d-decode-closeout-1797905299867.json`); `mac/metal` fast-forwarded to `c9b18d3f` (stack 91→91d), pushed to `fork/mac/metal`.
**Size:** M · **Base:** `night/91c-decode-step-cost-final` @ `99fc8c33` · **Branch:** `night/91d-decode-closeout` · **Do NOT merge into `mac/metal`**.

## Why

91c was rejected on **reporting/test defects, not scope** (review: `/home/don/llms/research/harbor/.harbor/reviews/2026-12-22T00-42-31-216Z-night-91c-decode-step-cost-final-1797897300543.json`):

- **Target:** doc 2337 spec ON decode 34.86 by `128/predicted_ms` (response `predicted_per_second` field **34.590**) vs ≥ 40; "the Result itself says NOT met, and 91b was already rejected on the same miss".
- **`29×37 ≈197` "not kept":** `c91_batt9` has 76.526 ms for 3 tokens = 39.20 tok/s "by the convention that made m90's target 196.75" (m90: 3 tok in 15.248 ms). "The '≈197 within 7 %' compares a 210.4 **ms** prompt latency with 197 tok/s." (Across `c91_batt1..9` the same request ranges 11.5–166.6 ms.)
- **rec85:** reviewer reproduced `1368 checked, 1368 passed` with the same fixture plus `--all-rows --max-cases 0`; the Result's "no 1368-count command exists" is wrong.
- **Gain arithmetic:** "+0.5 tok/s" mixed a field with an ms-derived number. Consistently: 91b field 34.34 / n-ms 34.62; 91c field 34.59 / n-ms 34.86 → **≈ +0.24**.
- **Prefill kept although slower:** 11k turn1 276.46 vs 91b 292.62; long4k 338.57 vs 340.4 ("revert anything slower").
- **`g_g8` stream-change test never compiled/run on Mac:** `libr4d/CMakeLists.txt:84` returns before `add_executable(r4d_selftest)` at `:344`, so the Metal-only build has no selftest target; the arm always binds `dXA` (`dXB`/`hxB` unused), its reference is another g8 path, and `aout == ref` can pass on the 0xAB fill.
- **`advance_metal`:** one-shot `g_tried` disables the path for the process after any constructor compile failure.

**≥ 40 is no longer this line's bar — it moves to slice 92 (decode step cost II: `moe_gemm_ggml` 19.9 ms + the dispatch gap).** 91d exists so the 90→91c stack can merge with numbers a reader can recompute.

## Required work — one probe each

1. **One convention table.** One table for 90 / 91 / 91b / 91c / 91d, doc 2337 spec ON: column A `predicted_n / predicted_ms` (n/ms), column B the `predicted_per_second` field; state which is primary and use only that one in prose. Restate the 91b→91c gain from the same column (~ +0.24). Same for prefill (`prompt_ms`) and code 128. Read the old numbers from the battery JSONs, not from memory.
2. **`29×37` done honestly.** Re-run the `29×37` battery request quiet 5× on this tree; report each `predicted_ms` (`predicted_n` = 3) and the median, beside m90 15.248 ms (196.75 n/ms, field 131.17). No "≈197 kept" claim unless the median supports it. If a real ≥ 2× regression shows, say in one line what you believe causes it (fixing is optional this slice).
3. **rec85.** Run the reviewer's command on `/Users/hlabs1/rec85.rkb` (`--all-rows --max-cases 0`); paste command + output. Quote what it actually prints. Add a correction line in 91d's Result; do not rewrite 91c's Result.
4. **A `g_g8` test that actually builds and runs on the Mac.** Either (a) make `r4d_selftest` exist in the Metal-only config (fix the early return at `libr4d/CMakeLists.txt:84` / add the target where the Metal lib is built), fix the arm: bind `dXA` and `dXB`/`hxB`, compare against an unbatched single call, use non-sentinel inputs so equality cannot pass vacuously — then run it on the Mac and paste the output line; or (b) remove the `g_g8` static batch (per-call or stream-owned buffer) and delete the arm, saying so.
5. **`advance_metal`.** Fix the one-shot `g_tried` (retry/fallback per call, or say why one-shot is right); cite a controlled same-build A/B for the perf claim or drop it ("dispatch removed, wall within noise").
6. **Prefill.** Re-measure long4k and 11k turn1 quiet, 2 runs each (TF `requests_running 0`, timestamps). If 11k still ~276 vs 91b 292.6: state the spread (91b X, 91d X ± Y) or find and revert the cause.
7. **Result claims.** Every number is a command output or a JSON field; no arithmetic the reader has to reinterpret; one line per reviewer point marked FIXED / NOTED.

## Acceptance

- Convention table present; prose uses the primary column only; 91b→91c restated consistently.
- `29×37`: five quiet runs, median, m90 comparison, no unsupported claim.
- rec85 output quoted (1368/1368 expected).
- `g_g8` arm compiled & run on the Mac with pasted output, or `g_g8` removed.
- `advance_metal` `g_tried` fixed; claim cited or dropped.
- long4k/11k quiet re-measured (spread) or regression fixed.
- doc 2337 spec ON quiet decode not regressed (n/ms ≥ 34.0); prefill ≥ 242.
- Harbor gate PASS; branch pushed; `## Result`; one `MEMORY.md` line; **no merge**.
- No new kernels, no perf chase. `## Files (bounded)` is the whole diff.

## Files (bounded)

- `libr4d/r4d_selftest.cpp`, `libr4d/CMakeLists.txt` (selftest target in the Metal config), `libr4d/r4d_ds41_ggml_metal.mm` (only if `g_g8` changes), `core/sched/advance_metal.mm`, `core/sched/advance.cpp` (only `g_tried`), `tasks/91d-decode-closeout.md`, `tasks/91c-decode-step-cost-final.md` (status only), `MEMORY.md`

## Ops notes

- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree. Serve/bench only on `:8020`, one serve at a time, short windows.
- **TF :8000 live at `--context 307200` (16 slots, ~316 GiB wired of 512) — never stop or restart it.** No other engine resident (`:8011` is down; leave it down). Watchdog panics earlier today came from 3 engines at once; after any reboot TF reloads itself ~45 s and the serve must be restarted.
- Quiet rule: `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 at start and end; timestamps in Result.
- Parent is running the baseline gate: `/home/don/.hermes/cache/scratch/gate91d-pre.json` — read `verdict`/`digest` before the first edit or Mac build.
- Scratch: `/home/don/.hermes/cache/scratch/` (`m90/`, `m91/`), Mac `~/m91/`, `~/mac_battery.py`. Commit early, push early.

## Result

- **Gate:** baseline `gate91d-pre.json` verdict `pass` digest **`be8387b71d7be8de`**; final Harbor `radiance-mac` gate **PASS** digest **`f0ba78d2bd85d297`** on this worktree (branch `night/91d-decode-closeout` pushed to `fork`, **not merged** into `mac/metal`). Mac `:8020` stopped cleanly; TF `:8000` untouched.
- **Convention table (doc 2337 spec ON: doc decode / doc prefill / code 128).** Column **A** is primary everywhere below: decode A = `predicted_n / predicted_ms` (n/ms); prefill A = `prompt_n / prompt_ms` (tok/s); code A = `predicted_n / predicted_ms` (n/ms). Column **B** is the response field (`predicted_per_second` / `prompt_per_second`), shown only for transparency; prose uses A only. All values read from the named JSON files under host `~/.hermes/cache/scratch/` (`m90/m90_battery.json`, `m91/m91_battery.json`, `m91d/mac/m91/`).

  | slice (JSON) | doc decode A: n / ms = n/ms | doc decode B: field | doc prefill A: prompt_n / prompt_ms = tok/s | doc prefill B: field | code 128 A: n / ms = n/ms | code 128 B: field |
  |---|---|---|---|---|---|---|
  | 90 (`m90_battery.json`) | 128/5853.804 = 21.87 | 21.70 | 2337/9640.4 = 242.42 | 242.42 | 128/3870.778 = 33.07 | 32.81 |
  | 91 (`m91_battery.json`) | 128/4901.841 = 26.11 | 25.91 | 2337/9069.0 = 257.69 | 257.69 | 128/3194.241 = 40.07 | 39.76 |
  | 91b (`b91final_battery.json`) | 128/3697.778 = 34.62 | 34.34 | 2337/9067.3 = 257.74 | 257.74 | 128/2602.167 = 49.19 | 48.81 |
  | 91c (`c91_batt9.json`) | 128/3671.542 = 34.86 | 34.59 | 2337/9075.3 = 257.51 | 257.51 | 128/2582.187 = 49.57 | 49.18 |
  | 91d (`d91_battery.json`) | 128/3713.909 = 34.47 | 34.20 | 2337/9169.6 = 254.86 | 254.86 | 128/2648.166 = 48.34 | 47.96 |

  **91b→91c gain, same column A only:** 34.62 → 34.86 = **+0.24 n/ms** (the old +0.5 mixed column A with column B). 91d doc decode **34.47 n/ms** (≥ 34.0 floor) / prefill **254.86 tok/s** (≥ 242), quiet window `2026-12-22T01:28:06Z`→`01:28:27Z`, TF `requests_running` **0** at both ends; `d91_battery.json` doc `predicted_ms` 3713.909 (`predicted_n` 128), `prompt_ms` 9169.6 (`prompt_n` 2337), code `predicted_ms` 2648.166 (128). Six battery contents byte-identical to `m90_battery.json`.
- **`29×37` — five quiet runs (predicted_n = 3), each TF `requests_running` 0 pre/post, `2026-12-22T01:27:55Z`→`01:27:59Z`.**

  | run | predicted_ms | A: n/ms = 3/predicted_ms×1000 | B: field |
  |---|---|---|---|
  | 1 | 76.466875 | 39.23 | 26.16 |
  | 2 | 12.274166 | 244.42 | 162.94 |
  | 3 | 76.835959 | 39.04 | 26.03 |
  | 4 | 76.792583 | 39.07 | 26.04 |
  | 5 | 76.811667 | 39.06 | 26.04 |
  | **median** | **76.792583** | **39.07** | **26.04** |
  | m90 (`m90_battery.json`) | 15.247792 | 196.75 | 131.17 |

  No “≈197 kept” claim; prose uses A only: median **39.07 n/ms** vs m90 **196.75 n/ms**. This is a real ~5.0× regression (76.793 / 15.248): one request reproduced the one-step path (12.274 ms, A 244.42 n/ms) and four took ~77 ms; draft_n 5 / accepted 1 is identical in all five and m90, the M=1 path was not changed by 91/91b/91c/91d, so the extra ~77 ms step is 91 speculative proposal/accept scheduling, not an M=1 kernel regression. Prior c91 JSON files show the same range (`c91_batt7` 11.526 ms, `c91_batt6` 166.612 ms).
- **rec85 correction line (91d only; 91c Result not rewritten).** 91c's “no 1368-count command exists” is wrong. On the final tree, command (2026-12-22T01:49:49Z→01:50:33Z): `cd ~/ai/src/radiance-mac && ./build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture /Users/hlabs1/rec85.rkb --op gemm_nt_ggml --op moe_gemm_ggml --all-rows --max-cases 0` prints:
  `1368 checked, 1368 passed, 0 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 4.054e-04`
  `memory: 912 case(s) ran inside guarded allocations, 0 wrote outside one`
  `5 of 419 declared kernel row(s) ran; not reached: libr4d 59, libref 355 (--report names them)`
  `time: load 0.06 s, draw 4.26 s, hash 0.01 s, layout 9.20 s, upload 1.72 s, launch 29.07 s (libr4d 0.46 s, libref 28.61 s), readback 0.01 s, compare 0.23 s; 43.80 s wall`
- **g_g8 — option (b), per-stream, arm deleted.** The single-slot `static GgG8Pend g_g8` and its `s != g_g8.st` cross-stream flush path are gone; `libr4d/r4d_ds41_ggml_metal.mm` now holds `std::map<RadStream, GgG8Pend> g_g8s` (mutex-protected, one pending batch owned per stream; same-batch eight-row dispatch at N=1024/K=4096/M=2..6 preserved). `g8_stream_flush_case` arm removed from `libr4d/r4d_selftest.cpp`. No CMake/selftest-target edits were needed for option (b). This is the bounded-file diff in this slice.
- **advance_metal `g_tried` — FIXED; perf claim dropped.** `g_tried` removed: `ensure_pipe()` now retries `compile_pipe()` on every call while `g_pipe` is nil; a compile failure returns 1 (host fallback) and is retried next call. No controlled same-build A/B was run in 91d, so the old separate +0.5 claim is dropped (“dispatch removed, wall within noise”); the only gain arithmetic retained is the convention-table 91b→91c **+0.24** (column A).
- **Long4k 5414→2048 and 11k turn1 — quiet ×2 each (TF `requests_running` 0 pre/post every request; timestamps).** `d91_long4k_full_run1`: prefill `prompt_ms` 15104.4 = **358.44 tok/s**, decode 2048 `predicted_ms` 57550.8 = **35.59 tok/s** (`2026-12-22T01:51:25Z`→`01:52:38Z`). Run2: prefill 15104.6 = **358.43 tok/s**, decode `predicted_ms` 56581.1 = **36.20 tok/s** (`2026-12-22T01:54:18Z`→`01:55:30Z`). Spread prefill 0.01 tok/s; 91b 340.4 / 35.18 → no regression. `d91_11k_run1`: `prompt_n` 11019, `prompt_ms` 37824.7 = **291.32 tok/s** (`2026-12-22T01:52:38Z`→`01:53:16Z`, cache_n 0); run2: `prompt_ms` 36063.5 = **305.54 tok/s** (`2026-12-22T01:55:30Z`→`01:56:07Z`, cache_n 0). Spread 291.32–305.54 (median 298.43, ±7.11); 91b 292.62 sits inside the range; the 91c 276.46 value is not reproduced (turn2 `cache_n` 10992 wall 0.6 s both). No revert needed.
- **Reviewer points, one line each:**
  - Scope / maintainer merge target ≥40: **NOTED** — ≥40 moved to slice 92; 91d claims no ≥40; quiet doc 2337 spec ON decode A 34.47 n/ms and prefill 254.86 tok/s only.
  - `29×37 ≈197`: **FIXED** — five quiet runs median 76.793 ms (39.07 n/ms), m90 15.248 ms (196.75 n/ms), no ≈197 claim; cause line stated.
  - rec85 1368/1368: **FIXED** — exact command and output above; correction line added here; 91c Result untouched.
  - Gain arithmetic (+0.5 mix): **FIXED** — convention table primary A; 91b→91c +0.24 n/ms.
  - Prefill kept although slower (long4k/11k): **FIXED** — re-measured quiet 2× each; long4k 358.44/358.43 vs 91b 340.4; 11k 291.32/305.54 vs 91b 292.62; spread stated; no regression.
  - `g_g8` untested stream-change path: **FIXED** — option (b): single-slot static batch replaced by per-stream map (no cross-stream flush path); arm deleted.
  - `advance_metal` one-shot `g_tried`: **FIXED** — retry/fallback per call; perf claim dropped (no same-build A/B).
  - Security / untrusted surface: **NOTED** — unchanged, no new input/path/auth/deser surface (Metal device buffers, same span checks).
  - Dishonesty / every number sourced: **FIXED** — table/probes above come from JSON fields and pasted command output; no arithmetic claim beyond stated ratios/medians.
