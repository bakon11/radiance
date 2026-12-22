# 91d — Decode stack close-out: honest numbers, real tests, no new perf chase

**Status:** ready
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
