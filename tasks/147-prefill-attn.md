# 147 — long-context prefill: sparse attention (DSA) prefill kernel

**Status:** open · **Size:** M–L · **Base:** `mac/metal` @ `21e556af` (+ rebase onto mac/metal before Mac turn) · **Branch:** `night/147-prefill-attn`

## What

At 130k the 21-chunk prefill is ~69 s; **`attn_sparse_sink` is ~427–444 ms per 6 144-token chunk
(~9 s, 13 %)**, flat in ctx after 136's pre-widened bf16 key cache path
(`ds_attn_widen_lf8` + `ds_attn_sparse_sink_nax_lf8_w`, 131–137 wave, family 2386 → 1634 ms on a
22k chunk; single-seq `cbs==ratio` only, widened buffers up to 512 MiB/stream sit OUTSIDE the VRAM
budget). 142 kept it flat (427 → 444 ms/chunk).

Research (rc2-roadmap): `mlx-lm` PR #2027 "Add fused Metal kernel for DSA sparse prefill" — reads
the selected latent rows once in a fused kernel instead of a gather + attention pair; #2013 is
the sparse-attention DSA port; `mlx-serve` #1605 shows wider kernels/chunk headroom; llama.cpp
#29335 warns the batched long-ctx attention path is where Metal falls off a cliff (batched only,
not this slice's single-seq prefill). `mlxcel` int8 latent slot is storage, not this slice.

**Goal: cut `attn_sparse_sink` on a 130k chunk ≥20 % (stretch ≥30 %) without regressing the 22k
row (>2 % = fail) — fused gather+attend (DSA sparse prefill) or wider key/window tiles, whichever
the tip profile says is the hot piece. Profile first; re-measure, do not trust a stale row.**

## How

1. Read `docs/reports/{136,142}` for what the widened-key path already does, then quiet `:8020`
   profile at the 130k prompt at your base (`profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`,
   `max_tokens 4`, spec ON): the `attn_sparse_sink` per-call shape in one 6 144-token chunk
   (q rows, window, heads, cbs/ratio, whether the wide path fired at 130k — name it).
2. Bench the candidate lever standalone at the real shape (committed `.metal` + command in
   report), wire with an env rollback knob (default on) and gates that leave the small bands
   (decode, short prompts) untouched unless measured.
3. Quiet `:8020` A/B 130k + 22k regression check (paired same window, base build vs slice build),
   kbench floors (`rows_ggml`, `rec78`, `rec91c_attn` 144/144, `m3` 56/56, `rec74 --op index`
   10/10, `rec93b`, `rec97`, `rec113`, `rec116`, `rec121`, `rec140`, `rec141`); new kernel owes a
   kbench fixture that runs it and compares values (worst rel_l2 quoted); bit-exact preferred,
   record md5 both arms at 22k if numerics drift.
4. Report `docs/reports/147-prefill-attn.md`, Result in this file, one MEMORY.md line, gate PASS
   digest on the pushed tip, push `fork night/147-prefill-attn`, **no merge**.

## Acceptance

- 130k `attn_sparse_sink` family −20 % vs same-window base (stretch −30 %); 22k no regression
  >2 %; whole 130k `prompt_ms` improved.
- kbench floors pass; new kernel has a fixture; determinism recorded; gate PASS on pushed tip;
  report says which band (cbs==ratio / wide-key path) the lever reaches.

## Stretch (not acceptance)

- 130k `prompt_ms` ≤ 64 s; attention family ≥35 % off.

## Harness (paste-ready)

- **Mac `:8000` daily UP (RC1) — rule (fact 2035): `:8000` down while any `:8020` serves.** Stop
  the listener (`lsof -tiTCP:8000 -sTCP:LISTEN`, terminate, confirm 0), keep down for the whole
  window, restart once at the end from the daily copy:
  `RADIANCE_BIN=$HOME/ai/src/radiance-mac-daily/build/bin/radiance bash scripts/mac/serve-mac-daily.sh 8000`
  (wait ~50 s, /v1/models 200, smoke `Reply with exactly: back online.`).
- Serve `:8020`: temp copy of `deploy/mac/mac-daily.yaml`, `sed -i '' -E
  's/^([[:space:]]*)port: [0-9]+/\1port: 8020/'`, launch
  `~/ai/src/radiance-mac/build/bin/radiance --config <tmp>` background, poll
  `http://127.0.0.1:8020/v1/models` (≤360 s), kill by PID. Profile adds `profile-ops: true` +
  `RADIANCE_PROFILE_EVERY=1`.
- Shared tree `~/ai/src/radiance-mac`; `MAC_SRC=ai/src/radiance-mac bash scripts/mac/mac-build.sh`;
  check `radiance-home` in the daily yaml after any rsync.
- kbench: `build/bin/rad-kbench --home build/radiance_home --fixture <rkb> --all-rows [--report]`.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo <worktree>`
  (`text_test`/`quant_test`/`recipe_test` `__FILE__` trap → `CCACHE_DISABLE=1` those `.o`,
  re-gate).
- **Lease chain: poll `/home/don/.hermes/cache/scratch/mac_free_146` (60 s) before ANY Mac
  ssh/build/bench; do host reading/coding first; when completely done (server killed, daily
  restored) `touch /home/don/.hermes/cache/scratch/mac_free_147`.** If earlier slices landed on
  `mac/metal` before your Mac turn, `git -C <your worktree> rebase mac/metal` (clean tree) first.
- Commit early, push `fork night/147-prefill-attn`, gate, no merge.
