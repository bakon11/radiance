# 92 — Decode verify step: reach ≥ 40 tok/s, and the short-prompt step regression

**Status:** blocked — merge review verdict **reject** (2026-12-22, `2026-12-22T07-05-36-254Z-night-92-decode-verify-step-1797922750707.json`, see `92b-decode-verify-step-fixes`); gate `feb6e514bbd0c286` PASS.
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

## Result

- **Gate:** baseline `gate92-pre.json` verdict `pass` digest **`ad76843fda477bf4`**; final Harbor `radiance-mac` gate **PASS** digest **`feb6e514bbd0c286`** on this worktree (branch `night/92-decode-verify-step` pushed to `fork`, **not merged** into `mac/metal`). Mac `:8020` stopped cleanly; TF `:8000` untouched.

| slice (JSON) | doc decode A: n / ms = n/ms | doc decode B: field | doc prefill A: prompt_n / prompt_ms = tok/s | doc prefill B: field | code 128 A: n / ms = n/ms | code 128 B: field |
  |---|---|---|---|---|---|---|
  | 91d (`d91_battery.json`) | 128/3713.909 = 34.47 | 34.20 | 2337/9169.6 = 254.86 | 254.86 | 128/2648.166 = 48.34 | 47.96 |
  | 92 (`final3_battery.json`) | 128/3557.042 = 35.99 | 35.70 | 2337/9085.4195 = 257.23 | 257.23 | 128/2495.551 = 51.29 | 50.89 |

  **92 vs 91d, column A only:** doc decode 34.47 → **35.99 n/ms** (+1.52; target ≥40 **NOT met**); prefill 254.86 → **257.23 tok/s** (≥242 ✓); code 128 48.34 → **51.29 n/ms** (≥33 ✓). Quiet window `2026-12-22T06:52:53Z`→`06:53:25Z`, TF `requests_running` **0** at both ends, `:8020` 0 listeners after kill. `final3_battery.json`: doc `predicted_ms` 3557.042 (`predicted_n` 128, draft 215/84), `prompt_ms` 9085.4195 (`prompt_n` 2337), code `predicted_ms` 2495.551 (128, draft 160/96); six battery contents byte-identical to `m90_battery.json`.
- **What landed (2 changes).** `ds_mhc_mix_part_q` in `libr4d/r4d_ds41_attn.metal` + grid hook in `libr4d/r4d_ds41_attn_metal.mm`: for decode rows (`rows <= 16 && width > 1024`, model width 5120) the mhc_mix partial grid is split to `rows*8*(MIX+1)` warps (one per q) with identical per-lane chains, wave sums and scratch layout; short-width rows stay on `ds_mhc_mix_part` (width gate keeps kbench hc=4 layout/order). `core/sched/advance.cpp`: host advance path after one stream sync instead of `rad_step_advance_metal`. Controlled same-tree A/B (both with qsplit): Metal advance `mhc_battery.json` doc 3617.078 ms (35.39), prefill 9311.5; host advance `noadv_battery.json` doc 3551.285 ms (36.04), prefill 9090.5; both six contents byte-identical m90, draft 215/84.
- **29×37 — five quiet runs (predicted_n = 3), each TF `requests_running` 0 pre/post (`tf_pre/post.running`), window `2026-12-22T06:53:50Z`→`06:54:03Z`.**

  | run | predicted_ms | A: n/ms = 3/predicted_ms×1000 | B: field |
  |---|---|---|---|
  | 1 | 73.741625 | 40.68 | 27.12 |
  | 2 | 12.504791 | 239.91 | 159.94 |
  | 3 | 74.102750 | 40.49 | 26.99 |
  | 4 | 74.067333 | 40.50 | 27.00 |
  | 5 | 74.138292 | 40.47 | 26.98 |
  | **median** | **74.067333** | **40.50** | **27.00** |
  | m90 (`m90_battery.json`) | 15.247792 | 196.75 | 131.17 |

  **Root cause stated, not fixed:** bimodal tiny-ctx spec step scheduling, not M=1 kernel speed and not draft yield — content `1073`, `predicted_n=3`, draft_n 5 / accepted 1 identical in all five runs and m90; one run (12.505 ms) hits the fast step schedule while four take ~74 ms (~5× m90). 29×37 median acceptance (≥190) **NOT met**.
- **Exactness.** Battery six contents byte-identical to `m90_battery.json` (`final3_battery.json`, `final2_battery.json`, `final_battery.json` all True). kbench Mac final build: rec74 30 checked/29 passed/1 failed (pre-existing `mhc_mix hc=8` host), rec74 `--op index_topk --op index_candidates` 6/6 (rel 0), `rows_ggml.rkb --all-rows --max-cases 1` 22/22 worst 1.824e-06; attn fixtures `rec91c_attn_m3/m5/m6/m7` `--op attn_sparse_sink --max-cases 0` **1238 checked/1238 passed/34 vacuous** worst 4.184e-05. New kernel `ds_mhc_mix_part_q` is exercised by the model serve (`mhc_q` A/B: doc 3703.166 without qsplit vs 3551.285 with, `noq_battery.json` vs `noadv_battery.json`) and its probe is the model's mhc_mix op (no kbench row matched it in rec74 due fixture row/width).
- **Tried and reverted (gg_warr2 / gg_g82 dense verify pairing).** Paired two output rows per threadgroup sharing x conversion (kbench gemm 180/180; standalone old-vs-new bitdiff only clean for H form). Fast per-G pair hit **doc 3171.155 ms = 40.36 n/ms** (`fpg_battery.json`, prefill 9093.8, draft 195/91) and file-scope `reassociate(off)` 3263.261 (39.22, draft 195/90, `rao_battery.json`), but both changed greedy content (six contents not m90: code/doc differ; draft acceptance 215/84→195/91), i.e. fast-math reassociation made the paired sums non-bit-identical to `gg_warr_row`. Bit-identical variants were slow: old-style `wv[32]` per row 3645.952 (35.11, `os_battery.json`, contents True) and float `xv[M][8]` H form 6343.827 (20.18, `h_battery.json`, contents True) — reverted `libr4d/r4d_ds41_ggml.metal` and `r4d_ds41_ggml_metal.mm` to HEAD. `full-detail` table in `docs/reports/92-decode-verify-step.md`.
- **Acceptance items, one line each:**
  - doc 2337 spec ON quiet decode ≥40 n/ms: **NOT met** — 35.99 (from 34.47).
  - prefill ≥242 / code ≥33: **met** — prefill 257.23, code 51.29.
  - 29×37 median ≥190 or root cause fixed/stated: **NOT met by median** (40.50); root cause stated above (bimodal scheduling, not fixed).
  - Battery six contents byte-identical: **met** (True).
  - kbench exact incl attn M=1..7, rec74, rows_ggml: **met** (rec74 29/30 with known hc=8 failure; index 6/6; rows_ggml 22/22; attn 1238/1238).
  - Every number quiet + convention table A primary/B field: **met** (timestamps/windows above).
  - No new unused symbols / new kernel probe: **met** — only `ds_mhc_mix_part_q` added, used by `mhc_mix_m` for decode rows; `advance_metal` Metal kernel is left in tree but no longer called (no new symbol).
  - Harbor gate PASS / pushed / Result / MEMORY line / no merge: **met** (see Gate line; `night/92-decode-verify-step` pushed, not merged).
