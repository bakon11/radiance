# 147 — long-context prefill: sparse attention (DSA) prefill kernel

**Status:** done — 130k `attn_sparse_sink` family −26.2 % (goal ≥20 % met; stretch ≥30 % missed), 22k −4.06 % (no regression), 130k `prompt_ms` 62.79 → 60.30 s (−3.96 %); numerics drift recorded (md5 both arms) · **Size:** M–L · **Base:** `mac/metal` @ `081e5d61` (145+146 merged; rebased clean from `21e556af`) · **Branch:** `night/147-prefill-attn`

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

## Result (147)

- **Lever landed:** single-pass bf16 PV on the wide DSA sparse-sink prefill kernel
  (`ds_attn_sparse_sink_nax_lf8_ws` in `libr4d/r4d_ds41_attn.metal`): drops the residual
  `p2 = bfloat(pv - float(p1))` PV MMA (16 → 8 PV MMAs per key block), plus two bit-exact shared
  changes — partial layout `[i][sgroup][lane]` (32 lanes hit 32 distinct banks; was `[s][lane][i]`
  = 2 banks) and one 8-bit key-validity mask read per lane per block (was 16 `kmode` loads).
  `ds_attn_sparse_sink_nax_lf8_wb` is the A/B + rollback arm (slice-136 exact numerics: old layout
  + p1+p2); rollback knob **`RADIANCE_ATTN_WS=0`** (default on), `RADIANCE_ATTN_KW=0` still
  disables the wide path. Files: `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`,
  `tools/bench147.mm`, `docs/reports/147-prefill-attn.md`, `tasks/147-prefill-attn.md`,
  `MEMORY.md`; code commit `2578f5a1`.
- **Result:** 130k quiet `:8020` profile row (same binary, `RADIANCE_ATTN_WS=0` off vs default on,
  profiled 130 099-token prompt, daily `:8000` down whole window): `attn_sparse_sink` family
  **8 627.8 → 6 367.6 ms (−26.2 %)** (ratio0 131.3 → 128.5, ratio1 2 593.7 → 1 939.6 (−25.2 %),
  ratio2 5 902.8 → 4 299.5 (−27.2 %); 800 calls), goal ≥20 % met, stretch ≥30 % missed; all other
  families flat; profiled `prompt_ms` 64 664.9 → 62 117.0 (−3.94 %). Wide path fired at 130k:
  trace `ds_attn_sparse_sink_nax_lf8_wb/_ws grid=4 x 6144 tg=128 (widen 3584)`, single-seq
  `cbs==ratio` lf8 band. Row bench `tools/bench147.mm` M=6144: ratio1 `_wb` 13.04 → `_w`
  (layout+mask, bit-exact) 11.17 → `_ws` 9.35 ms (1.395× vs `_wb`); ratio2 13.59 → 11.96 → 10.12
  ms (1.344×); `w`-vs-`wb` bitdiff 0/201 326 592. Unprofiled paired 130k `prompt_ms` 62 785.1 →
  **60 298.5 (−3.96 %)**, 22k 10 425.4 → **10 001.8 (−4.06 %)** — no regression.
- **Exactness/kbench:** numerics drift recorded — spec-OFF deterministic 22k row (`max_tokens 16`):
  off md5 `7e6de7fe85a11d871afa0b21c2deb7a4` (len 90, equals slice-145 baseline) vs on md5
  `48cb7eee80b874f9177f957e6d7e29ad` (len 91, repeatable 2/2 fresh boots); ~1 completion-tail
  token differs due to bf16 PV rounding. Kbench floors all equal slice-142/146 values:
  rows_ggml 22/22 1.824e-6, rec78 40/40 4.418e-5, rec91c_attn_m3 56/56 1.404e-4, rec91c_attn
  144/144 4.236e-4, rec74 29/30 (pre-existing mhc_mix fail) + `--op index` 10/10 exact,
  rec93b 16/16 1.886e-2, rec97 4/4 1.886e-2, rec113 8/8 1.652e-5, rec116 8/8 7.785e-5,
  rec121 8/8 5.307e-5, rec140 12/12 5.307e-5, rec141 14/14 1.952e-4. New-kernel fixture:
  rec93b_prefill case runs `ds_attn_sparse_sink_nax_lf8_ws` (trace grid=4 x 65 widen 66),
  16/16 1.886e-2 (`_wb` off arm same); `--record-rows --op attn_sparse_sink` recorded 0 cases, so
  the existing prefill fixture is the oracle (as 146).
- **Gate:** code commit `2578f5a1` gate **`5f78ca61750f13cb` PASS** (build-host 673 145 ms, build-mac 4 957 ms, smoke-mac `radiance-on-mac-ok` 142 ms, 3 steps PASS; evidence `/home/don/llms/research/harbor/.harbor/evidence/2026-12-27T07-42-38-981Z-radiance-mac-5f78ca61750f13cb.json`). Docs+Result+MEMORY commit sits on top of the gated code commit (no code change after gate).
- Mac state left: `:8020` dead, `:8000` daily restored+smoked ("back online."), shared tree built
  from branch, lease `mac_free_147` touched; no merge; fork pushed without `-f`.
