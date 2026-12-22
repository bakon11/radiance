# 92 — Decode verify step: reach ≥ 40 tok/s, and the short-prompt step regression

**Status:** ready
**Size:** L · **Base:** `mac/metal` @ `9312eea9` (91→91d merged) · **Branch:** `night/92-decode-verify-step` · **Do NOT merge into `mac/metal`**.

## Where the merged stack stands (quiet, TF `requests_running 0`)

- doc 2337 spec ON: **decode 34.47 n/ms** (`predicted_n/predicted_ms`, primary; field 34.20), **prefill 254.86 tok/s**; code 128: **48.34 n/ms**; six battery contents byte-identical to m90.
- long4k 5414→2048: prefill 358.44 / decode 35.59–36.20. 11k turn1 291.3–305.5 (median 298.4 ±7.1), turn2 0.6 s.
- **29×37 (3-token reply) regressed:** median **76.79 ms = 39.07 n/ms** (91d, 5 runs) vs m90 **15.248 ms = 196.75 n/ms**; draft_n 5 / accepted 1 in both. `29×37` warm prompt_ms 210.4.
- Step budget (spec ON q=6, ctx 2337; `docs/reports/91c-decode-profile.md`): ops ≈ 52–55 ms/step — `moe_gemm_ggml` 80c 19.92, `attn_sparse_sink` 40c 6.37, `gemm_nt_ggml` 562c 5.50, `mhc_mix` 86c 4.74, `embed_lookup_planes` 2c 3.40 (host), `qsa_work` 3c 2.66, `logits_gemm_ggml` 2c 2.08, `moe_gemm_q` 6c 1.97, `row_topk` 1c 1.27, `gemm_nt` 59c 1.19, `mhc_post_collapse_rmsnorm` 38c 0.91, `index_topk` 8c 0.36. Wall ≈ **84 ms/step** (44 steps, 128 tok, 3713.9 ms) → **gap ≈ 30 ms** = `advance_all ACCEPT` sync + ~1593 launches.
- Already paid for and lost (don't repeat without a new idea): warp-per-output MoE verify (slower, inexact), 1024-thread `mhc_mix` (no gain), 8-head `mh8` attention (slower), vector `fma` x-loads (not byte-identical); Metal advance kernel kept (+0.25 only).

## Objective

1. **doc 2337 spec ON decode ≥ 40 n/ms** quiet (from 34.47; −16% step time).
2. **29×37 fixed** — median ≥ 190 n/ms (m90 196.75), or root cause found and fixed: is it one extra step (step count differs from m90) or ~30 ms extra per step at tiny ctx? The 5-run spread (12.3–76.8 ms) says step/spec scheduling, not kernel speed. Don't regress 2337 while fixing it.

Levers (evidence-first, measure each): `moe_gemm_ggml` 19.9 ms / 80 calls (the largest — verify batch M 1..6 rows × 58 layers: fewer dispatches per layer or a grouped-expert dispatch); dispatch count (~1593 × ~23 µs ≈ 30 ms) — fewer encoders/dispatches or argument buffers; `embed_lookup_planes` 3.4 ms host → device; the remaining ACCEPT sync (advance kernel landed, so find what still waits). Reject what doesn't measure; keep the diff minimal.

## Acceptance

- doc 2337 spec ON quiet decode **≥ 40 n/ms**, prefill ≥ 242, code ≥ 33; 29×37 median ≥ 190 n/ms (≥ 3 quiet runs, draft stats noted) or root cause fixed & stated.
- Battery six contents byte-identical to `m90_battery.json`; kbench exact (incl. `attn_sparse_sink` M=1..7 rows added in 91c, rec74, rows_ggml).
- Every number quiet (`tensorfold:requests_running` 0 at start/end, timestamps), convention table as in 91d (column A `predicted_n/predicted_ms` primary, field second).
- No new unused symbols; any new kernel has a probe that needs it.
- Harbor gate PASS; branch pushed (`GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh`); `## Result`; one `MEMORY.md` line; **no merge**.

## Files (bounded)

- `libr4d/r4d_ds41_*.metal`, `libr4d/r4d_ds41_*_metal.mm`, `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_plugin.h`, `libr4d/r4d_selftest.cpp`
- `core/sched/advance_metal.mm`, `core/sched/advance.cpp`, `core/engine_draft.cpp` (only if the 29×37 step-count cause is there), `core/sched/*.h` (only if needed)
- `data/kbench_rows/*`, `docs/reports/92-decode-verify-step.md`, `tasks/92-decode-verify-step.md`, `MEMORY.md`

## Ops notes

- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree. Serve/bench only on `:8020`, one at a time, short windows.
- **TF :8000 live at `--context 307200` (16 slots, ~316 GiB wired of 512) — never stop or restart it.** No other engine resident (`:8011` down — leave it). After a Mac reboot TF reloads itself ~45 s; restart your serve.
- Quiet rule: `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 at start and end; timestamps in Result.
- Parent is running the baseline gate: `/home/don/.hermes/cache/scratch/gate92-pre.json` — read `verdict`/`digest` before the first edit or Mac build.
- Scratch: `/home/don/.hermes/cache/scratch/` (`m90/`, `m91/`), Mac `~/m91/`, `~/mac_battery.py`. Commit early, push early.
