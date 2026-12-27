# 149 — decode: MoE per-expert slot grouping (verify band M=1+depth)

**Status:** open · **Size:** L · **Base:** `mac/metal` @ `21e556af` (+ rebase before Mac turn) · **Branch:** `night/149-decode-moe-slots`

## What

RC1 single-stream decode is 55.5 tok/s combined (BetterBench quick; spec ON: DSpark 5 drafts,
adaptive depth, `draft-depth-lawless 3`, acceptance 48 %). Step budget ~50.4 ms at ~2.9 tok/step
(`docs/plans/decode-halving.md` §2, 143): **`moe_gemm_ggml` (iq2/iq3 gate_up + down) is the
biggest family (~27 %, ~19.9 ms in the 95/96 profile; re-measure at tip)**, then `gemm_nt_ggml`
12 %, `attn_sparse_sink` 9 %, `mhc_mix` 5.87 ms (11.6 %). The MoE decode kernel works per routed
row (rows = M × top_k padded), re-reading each expert's weights for every row that hits it.

Research (rc2-roadmap): per-expert slot grouping — build `slots[] = (expert, start, cnt)` per
layer, grid over a *slot* (not a routed row), kernel carries 1–2–3–4 tokens in registers so the
weight is read once per expert and no row is padded (general MoE-inference technique, as in
mlx-serve #1553 "run a whole decode batch on the fused mxfp4 MoE" and llama.cpp's MoE decode).
Decode batch is M = 1 + draft depth (greedy M=4; adaptive up to 5–6): most experts receive
>=2 rows from the same sequence — grouping them is pure win when hits cluster.

**Goal: cut the MoE decode family ≥25 % (stretch ≥35 %) at the spec-ON step without changing
output (byte-identical preferred; association drift allowed only with recorded hashes) and
without regressing spec-OFF decode >2 %; report a committed step-time bench + profile.**

## How

1. Quiet `:8020` DECODE profile at the tip (spec ON, ~22k ctx and a short prompt; temp yaml
   `profile-ops: true` + `RADIANCE_PROFILE_EVERY=1`, `max_tokens` small): per-call MoE rows (calls
   per step, M, rows, experts touched, rows/expert for the verify band) and the family total.
   Also take the spec-OFF band for the regression check.
2. Quantify the grouping win first with a committed row bench (`tools/bench_moe_decode.mm`, real
   shapes, command in the report) — slots (expert, start, cnt) built on host, grid.z = slot, each
   slot reads its expert once and loops its cnt tokens in registers. Bench old vs new at M=4 and
   M=1.
3. Wire behind an env rollback knob (default on) with the old path intact for shapes outside the
   band; add a kbench fixture that runs the new kernel and compares values (worst rel_l2 quoted).
4. Quiet `:8020` step-time A/B (committed `tools/bench*.mm` or profile family table) + engine
   content check: 22k spec-OFF md5 and spec-ON short answers same as base (or record new).
5. kbench floors (`rows_ggml`, `rec78`, `rec91c_attn` 144/144, `m3` 56/56, `rec74 --op index`
   10/10, `rec93b`, `rec97`, `rec113`, `rec116`, `rec121`, `rec140`, `rec141`), report
   `docs/reports/149-decode-moe-slots.md`, Result in this file, one MEMORY.md line, gate PASS on
   pushed tip, push `fork night/149-decode-moe-slots`, **no merge**.

## Acceptance

- MoE decode family −25 % at the spec-ON step (stretch −35 %) vs same-window base; spec-OFF no
  regression >2 %; whole step profile improved; content determinism recorded (md5 both arms);
  kbench floors; new kernel has a fixture; gate PASS on pushed tip.

## Stretch (not acceptance)

- Combined decode ≥70 tok/s on the next BetterBench quick (from 55.5).

## Harness

- **fact 2035: `:8000` daily DOWN while any `:8020` serves** (stop listener, keep down whole
  window, restart once at end from `~ai/src/radiance-mac-daily`:
  `RADIANCE_BIN=$HOME/ai/src/radiance-mac-daily/build/bin/radiance bash scripts/mac/serve-mac-daily.sh 8000`,
  ~50 s, /v1/models + smoke `Reply with exactly: back online.`).
- Serve `:8020`: temp copy of `deploy/mac/mac-daily.yaml`, `sed -i '' -E
  's/^([[:space:]]*)port: [0-9]+/\1port: 8020/'`, run `~/ai/src/radiance-mac/build/bin/radiance
  --config <tmp>` in background, poll /v1/models ≤360 s, kill by PID. Profile adds
  `profile-ops: true` + `RADIANCE_PROFILE_EVERY=1`.
- Shared tree `~/ai/src/radiance-mac`; `MAC_SRC=ai/src/radiance-mac bash scripts/mac/mac-build.sh`.
- kbench: `build/bin/rad-kbench --home build/radiance_home --fixture <rkb> --all-rows [--report]`.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo <worktree>`
  (`text_test`/`quant_test`/`recipe_test` `__FILE__` trap → `CCACHE_DISABLE=1` those `.o`).
- **LEASE: poll `/home/don/.hermes/cache/scratch/mac_free_148` (60 s) before ANY Mac work; host
  work first; touch `mac_free_149` when completely done.** Rebase onto mac/metal on a clean tree
  before your Mac turn if the tip moved; abort on conflict and note it. `git push` alone, no `-f`.
- **DEADLINE 06:00 CST 2026-12-27 (hard): report + gate + push by 05:30 CST. If your Mac turn
  starts after 04:00, do the smallest complete lever; if the flag hasn't arrived by 04:30, note
  blocked, touch your flag, report.**
- Do NOT cite TensorFold. Commit early.
