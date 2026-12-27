# 146 — long-context prefill: MoE wide tiles / expert-slot grouping

**Status:** open · **Size:** M–L · **Base:** `mac/metal` @ `21e556af` (+145 rebase if it landed) · **Branch:** `night/146-prefill-moe`

## What

At 130k the 21-chunk prefill is ~69 s; **`moe_gemm_ggml` is the largest flat family: 831–854 ms
per 6 144-token chunk (~17.7 s, 25 %)** — flat in ctx, so it is a rate limit on every long
prompt (and on short prompts too: 850 ms/chunk at 22k in the 131–137 wave). 98/131–137 wave
already left: `gg_nax_moe_i8` int8×int8 NAX, half NAX, 128-row hot tile, q128 apply, m2 merged
tiles; the remaining kernel is **apply ≈60 %, staging ≈20 %, ALU/latency bound** (mac-harness
note, "a same-weight replay points at ALU/latency, not DRAM").

Research (rc2-roadmap): llama.cpp PR #34165 (unified-memory `set_tensor_async` fast path — no
redundant blit when the queue is idle: MoE offload up to 2×), #35657 (Q4_K `mul_mm_tensor` KS=64
+ uint SWAR dequant), #35281 (narrow-B tensor GEMM); mlx-serve #1605 ("the MoE use wider
kernels" on M5 NAX); mlx-serve #1553 (whole decode batch on the fused MoE — not this slice).

**Goal: cut `moe_gemm_ggml` at the 130k chunk ≥15 % (stretch ≥25 %) without regressing the 22k
row (>2 % = fail), by widening the NAX MoE tile / grouping rows per expert slot (one weight
read per expert, rows unpadded) or the staging/applied split — whatever the tip profile says is
the biggest piece.** Profile first; re-measure, do not trust a stale row.

## How

1. Read `docs/reports/142` (family table 130k) and `docs/reports/{131,134,136}` for what the MoE
   wave already landed (gates env: `RADIANCE_MOE_M2`, `RADIANCE_MOE_HOT`, `RADIANCE_MOE_Q128`).
2. Quiet `:8020` profile at the 130k prompt at your base (`profile-ops: true`,
   `RADIANCE_PROFILE_EVERY=1`, `max_tokens 4`, spec ON): per-call shape of `moe_gemm_ggml` in one
   6 144-token chunk (gate_up rows, down rows, rows per expert) — name the hot row.
3. Bench the candidate lever standalone at the real shape (committed `.metal` or tools/bench_moe*.mm
   style with command in the report), then wire it with an env rollback knob (default on) and
   gates that leave small bands (decode verify, 16/17-token tails) on the old kernel unless measured.
4. Quiet `:8020` A/B 130k + 22k regression check (paired same window, base build vs slice build),
   kbench floors (`rows_ggml`, `rec78`, `rec91c_attn` 144/144, `m3` 56/56, `rec74 --op index` 10/10,
   `rec93b`, `rec97`, `rec113`, `rec116`, `rec121`, `rec140`, `rec141`). New kernel owes a kbench
   fixture that runs it and compares values (worst rel_l2 quoted). If numerics change (int8
   recipe), record the new content md5 both arms at 22k and say so.
5. Report `docs/reports/146-prefill-moe.md`, Result in this file, one MEMORY.md line, gate PASS
   digest on the pushed tip, push `fork night/146-prefill-moe`, **no merge**.

## Acceptance

- 130k `moe_gemm_ggml` family −15 % vs same-window base (stretch −25 %); 22k no regression >2 %;
  whole 130k `prompt_ms` improved.
- kbench floors pass; new kernel has a fixture; determinism recorded; gate PASS on pushed tip.

## Stretch (not acceptance)

- 130k `prompt_ms` ≤ 63 s; MoE family ≥30 % off.

## Harness (paste-ready)

- **Mac `:8000` daily UP (RC1) — rule (fact 2035): `:8000` must be DOWN while any `:8020` runs.**
  Stop the listener (`lsof -tiTCP:8000 -sTCP:LISTEN`, terminate, confirm 0), keep down for the
  whole window, restart once at the end from the daily copy:
  `RADIANCE_BIN=$HOME/ai/src/radiance-mac-daily/build/bin/radiance bash scripts/mac/serve-mac-daily.sh 8000`
  (wait ~50 s, /v1/models 200, smoke `Reply with exactly: back online.`).
- Serve `:8020`: temp copy of `deploy/mac/mac-daily.yaml`, `sed -i '' -E
  's/^([[:space:]]*)port: [0-9]+/\1port: 8020/'`, launch
  `~/ai/src/radiance-mac/build/bin/radiance --config <tmp>` in background, poll
  `http://127.0.0.1:8020/v1/models` (≤360 s), kill by PID at the end. Profile adds
  `profile-ops: true` in the temp yaml + `RADIANCE_PROFILE_EVERY=1` env.
- Shared tree `~/ai/src/radiance-mac`; `MAC_SRC=ai/src/radiance-mac bash scripts/mac/mac-build.sh`
  to rsync+build; check `radiance-home` in `~/ai/src/radiance-mac-daily/deploy/mac/mac-daily.yaml`
  still points at the daily copy after any rsync.
- kbench: `build/bin/rad-kbench --home build/radiance_home --fixture <rkb> --all-rows [--report]`.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo <worktree>`
  (the `text_test`/`quant_test`/`recipe_test` `__FILE__` build-host trap → rebuild those `.o`
  with `CCACHE_DISABLE=1`, re-gate).
- **Lease chain: poll `/home/don/.hermes/cache/scratch/mac_free_145` (60 s) before ANY Mac
  ssh/build/bench; do host reading/coding first; when completely done (server killed, daily
  restored) `touch /home/don/.hermes/cache/scratch/mac_free_146`.** If slice 145 landed on
  `mac/metal` before your Mac turn, `git -C <your worktree> rebase mac/metal` (clean tree) first.
- Commit early, push `fork night/146-prefill-moe`, gate, no merge.
