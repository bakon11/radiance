# 93 — Prefill compute II: doc 2337 prefill ≥ 1,000 tok/s

**Status:** ready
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
- `data/kbench_rows/*`, `docs/reports/93-prefill-profile.md`, `tasks/93-prefill-compute-2.md`, `MEMORY.md`

## Ops notes

- **The Mac is busy with slice 92 (child `sa-0-be79dc8c`) until the flag file `/home/don/.hermes/cache/scratch/mac_free_93` exists.** Until then: host-side work only (read code, analyze existing logs, plan) — no ssh, no builds, no `:8020`.
- When the flag exists: read `/home/don/.hermes/cache/scratch/gate93-pre.json` (`verdict` / `digest`); if it is not there, run `cd /home/don/llms/research/harbor && bun workflow/src/cli.ts gate radiance-mac --repo <this worktree>` yourself and cite the digest. Do not edit or build before that gate passes.
- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree. Serve/bench only `:8020`, one at a time, short windows.
- **TF :8000 live at `--context 307200` (16 slots, ~316 GiB wired of 512) — never stop or restart it.** No other engine resident (`:8011` down). After a Mac reboot TF reloads itself ~45 s; restart your serve.
- Quiet rule: `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 at start and end; timestamps in Result.
- Scratch: host `/home/don/.hermes/cache/scratch/` (`m90/`, `m91/`), Mac `~/m91/`, `~/mac_battery.py`.
