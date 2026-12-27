# 93 — Prefill compute II: doc 2337 prefill ≥ 1,000 tok/s

**Status:** merged — via close-out chain `93b` → `93c` (review **merge** `2026-12-22T17-38-49-297Z-night-93c-prefill-closeout-fixes-1797960067984.json`), `mac/metal` = `fdc32e59` (merge commit, gate `a16de376b0c71280` PASS); gate `9743df79bd8ed930` PASS.
**Size:** L · **Base:** `mac/metal` @ `9312eea9` (91→91d merged) · **Branch:** `night/93-prefill-compute-2` · **Do NOT merge into `mac/metal`**.

## Where the merged stack stands (quiet, TF `requests_running 0`)

| prompt (prefill) | 90 | now (91d merged) | TF `:8000` |
|---|---|---|---|
| doc 2337 | 242.42 tok/s | **254.86** (9,169.6 ms) | 981 |
| long4k 5414 | 343.29 | **358.44** | — |
| 11,019 turn 1 | 244.58 | **~298** (291.3–305.5, median 298.4 ±7.1) | — |

Prefill has not had its own slice since 90 (the 91 line touched it only incidentally); TF is ~3.8× faster on doc prefill. Decode (do not regress): doc 2337 spec ON **34.47 n/ms**, code 128 48.34 n/ms, six battery contents byte-identical to m90.

90's post-change profile (`tasks/90-prefill-compute.md`): doc prefill profiled 12,650 ms → `moe_gemm_ggml` 4,255, `gemm_nt_ggml` 2,793, `attn_sparse_sink` 1,908. **Profile the current tree first** — that split is from the slower 90 tree.

What exists already: dense tile `gg_tile_dense64` (BM=64×128-col threadgroup, M≥64) in `libr4d/r4d_ds41_ggml.metal`; MoE prefill band (BM=32 tile per ceil(cnt/32) block, ≥24 routed rows per expert); mh4 shared-KV attention; `docs/reports/91c-decode-profile.md` is the decode-side report.

## Objective

- **doc 2337 prefill ≥ 1,000 tok/s** quiet (from 254.86, ×3.9); long4k ≥ 1,100; 11k turn 1 ≥ 1,000. Stretch: ≥ 2,000. Reference: TensorFold on this box measures **936 tok/s** on doc 2337 (`prefill_seconds` 2.4957, 2026-12-22 probe); Ash Hart's M5U TF claims **4,300 tps prefill** (X, 2026-12-21) — 400 was unambitious.
- Keep decode: doc 2337 spec ON ≥ 34.0 n/ms and code 128 ≥ 33 n/ms.
- First: `docs/reports/93-prefill-profile.md` — per-op tables for a doc-2337 prefill (and 11k if cheap), raw dump paths, negative-duration note — then attack the biggest items (moe prefill grouping/tiles, dense GEMM tiles, attention prefill, whatever the profile says).

## Acceptance

- doc 2337 prefill ≥ 1,000 tok/s, long4k ≥ 1,100, 11k ≥ 1,000, all quiet (TF `requests_running 0` at start/end, timestamps); decode/code floors kept.
- Battery six contents byte-identical to `m90_battery.json`; kbench exact (incl. `attn_sparse_sink` M=1..7 rows, rec74, rows_ggml).
- Committed profile report with per-op tables + raw dump paths; every claim reproducible from a command output or JSON field (91d convention: prefill = `prompt_n / prompt_ms`).
- Harbor gate PASS; branch pushed (`GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh`); `## Result`; one `MEMORY.md` line; **no merge**.

## Files (bounded)

- `libr4d/r4d_ds41_*.metal`, `libr4d/r4d_ds41_*_metal.mm`, `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_plugin.h`, `libr4d/r4d_selftest.cpp`
- `core/**` only if a host-side prefill path needs it (name it in Result)
- `data/kbench_rows/*`, `docs/reports/93-prefill-profile.md`, `docs/reports/tf-metal-kernel-notes.md`, `tasks/93-prefill-compute-2.md`, `MEMORY.md`

## Ops notes

- **The Mac is busy with slice 92 (child `sa-0-be79dc8c`) until the flag file `/home/don/.hermes/cache/scratch/mac_free_93` exists.** Until then: host-side work only (read code, analyze existing logs, plan) — no ssh, no builds, no `:8020`.
- When the flag exists: read `/home/don/.hermes/cache/scratch/gate93-pre.json` (`verdict` / `digest`); if it is not there, run `cd /home/don/llms/research/harbor && bun workflow/src/cli.ts gate radiance-mac --repo <this worktree>` yourself and cite the digest. Do not edit or build before that gate passes.
- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree. Serve/bench only `:8020`, one at a time, short windows.
- **TF :8000 live at `--context 307200` (16 slots, ~316 GiB wired of 512) — never stop or restart it.** No other engine resident (`:8011` down). After a Mac reboot TF reloads itself ~45 s; restart your serve.
- Quiet rule: `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 at start and end; timestamps in Result.
- Scratch: host `/home/don/.hermes/cache/scratch/` (`m90/`, `m91/`), Mac `~/m91/`, `~/mac_battery.py`.

## Result

- **Gate:** final Harbor `radiance-mac` gate **PASS** digest **`9743df79bd8ed930`** on code commit `d5198ed9` (build-host passed, build-mac passed, smoke-mac passed); baseline `gate93-pre.json` PASS digest `b334764c21c4b062` on `eedece07`. Branch `night/93-prefill-compute-2` pushed to `fork` (not merged).
- **Profile/report:** `docs/reports/93-prefill-profile.md` committed with final doc-2337 prefill per-op family table; raw dumps host `~/.hermes/cache/scratch/m93/prof_final.log` (current), `prof_doc1.log` (before), `prof_A2.log` (mid); Mac `~/m93/`. Final profiled sum 4157.8 ms: `moe_gemm_ggml` 1414.4, `gemm_nt_ggml` 893.0, `attn_sparse_sink` 875.5, `gemm_nt` 180.4, `moe_scatter` 137.7, `gemm_nt_f32` 126.5, `index_score` 118.7, `index_topk` 115.8, `embed_lookup_planes` 75.2, `embed_lookup_ggml` 72.3, `mhc_mix` 69.9. Negative-duration device rows are sub-resolution event pairs noted in the report.
- **doc 2337 prefill — 529.49 tok/s (target >= 1,000: MISSED).** `bat_mh8.json` quiet window `2026-12-22T11:28:51Z` -> `11:29:04Z`; TF `tensorfold:requests_running` 0 at both ends and TF prompt/generation token counters unchanged (84321641 / 551676): prefill `prompt_n/prompt_ms = 2337/4413.2 ms = 529.49 tok/s`. Six battery contents **byte-identical** to `m90_battery.json`; `bat_mh8.json` `29x37`/`haiku`/`17x23`/`hello`/`code`/`doc` all match.
- **decode/code floors kept:** doc decode A `128/3507.2 = 36.50 n/ms` (>= 34.0 floor; 91d 34.47); code 128 A `128/2586.6 = 49.48 n/ms` (>= 33 floor; 91d 48.34).
- **long4k — 490.81 tok/s (target >= 1,100: MISSED).** `long4k.json`, quiet `2026-12-22T11:30:52Z` -> `11:31:23Z`, TF `requests_running` 0 at start/end (token counters unchanged): `5414 / 11030.8 ms = 490.81 tok/s`. **11k turn-1 probe — 539.63 tok/s (target >= 1,000: MISSED).** `p11k.json`, same quiet window, `11015 / 20412.0 ms = 539.63 tok/s` (prompt built as in `d91_11k.py`, max_tokens 1).
- **kbench (Mac, libref oracle):** `rows_ggml.rkb --all-rows --max-cases 1` 22 checked / 22 passed, worst rel_l2 1.824e-06; `rec91c_attn*.rkb` (M3/M5/M6/M7 + base) all checked rows passed (worst rel_l2 <= 4.507e-05); `rec74.rkb --all-rows --max-cases 1` 30 checked / 29 passed / 1 failed (pre-existing libref host `mhc_mix` hc=8 mismatch, unchanged).
- **Landed:** Metal 4 `matmul2d` 64x128x32 prefill paths for `gemm_nt_ggml` (q8_0/q5_K/q6_K bf16/f32) and `moe_gemm_ggml` (iq2_xxs/iq3_xxs, expert-grid `(N/128, n_expert)`, one 64-row block loop per expert); dense half weight residual compensation (`kCompDense=true`, hi+lo second MMA) restores byte-identical battery content; MoE uncompensated (`kCompMoe=false`) and unused second shared tile dropped; attention scalar `mh8` (8 heads/threadgroup, half q/e4, NKMAX 640, 32448 B shared) 1265 -> 875 ms with unchanged outputs; host fast row `host_embed_planes_ds41` (u4/f16/i8 -> bf16, 8 std::threads, libr4d `RAD_DOMAIN_HOST` priority 60) for the 103 GiB Engram table; MSL4 pointer qualifiers in ggml/attn helpers.
- **Tried/reverted:** Metal 4 matmul2d sparse attention (`ds_attn_sparse_sink_nax_{lf8,bf}`) was 2.4x faster in the row bench but changed the doc-2337 battery text; dispatch disabled (scalar mh4/mh8 kept). Uncompensated dense and fully uncompensated dense+MoE also broke the battery text; dense compensation alone is the minimal exact combination (MoE compensation was unnecessary). `mh8` uses half q/e4 storage; q values in the model are in half range and the six contents verify it.
- **Left on the table / targets not met:** 1000/1100/1000 targets are ~2x away; profile still dominated by MoE 1.41 s, comp dense 0.89 s, scalar attention 0.88 s. Next slices should attack MoE weight-decode amortisation (M16 sub-blocks, K64/K128 slabs, int8 NAX) and dense staging/occupancy, and must keep the byte-identical battery gate in the loop.
