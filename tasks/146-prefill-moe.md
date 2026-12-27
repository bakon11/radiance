# 146 — long-context prefill: MoE wide tiles / expert-slot grouping

**Status:** done — 130k `moe_gemm_ggml` family −15.96 % (goal ≥15 % met; stretch ≥25 % missed), 22k −5.22 % (no regression), 130k `prompt_ms` 65.56 → 62.50 s (−4.67 %) · **Size:** M–L · **Base:** `mac/metal` @ `4059db1e` (145 merged; rebased from `21e556af`) · **Branch:** `night/146-prefill-moe`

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

## Result (146)

- **Lever landed:** 64-column warp-active Q128 tile for the i8 MoE prefill band
  (`gg_nax_moe_dev_iq2/iq3_q128w` in `libr4d/r4d_ds41_ggml_i8.metal`): a 256-thread threadgroup
  owns one 64-col weight panel and walks an expert's rows in 128-row chunks; each of the 8 warps
  runs its own `16×64×128` int8 `matmul2d` (`execution_simdgroup`) on the shared decoded panel,
  and a warp-uniform `m < rows` guard lets idle warps skip the MMA (they still stage the panel).
  Double-buffered panel + scale staging (`pitch 144`, one barrier per 128-K block); destination
  layout from mlx-serve `gather_qmm_int8_nax` (SM=16, BN=64, GS=128). Same q128 requant/fma order
  → expected bit-identical arithmetic. Rollback `RADIANCE_MOE_Q128W=0` (default on; requires
  `N%64==0 && K%128==0`); `RADIANCE_MOE_Q128=0`/`HOT=0`/`M2=0` still reach 131/134/127.
  Files: `libr4d/r4d_ds41_ggml_i8.metal` (sha256 `375cc4ed…ef97`), `libr4d/r4d_ds41_ggml_metal.mm`,
  `tasks/146-prefill-moe.md`, `docs/reports/146-prefill-moe.md`, `MEMORY.md`.
- **Result:** 130k quiet `:8020` profile row (base arm vs default arm, same binary,
  `RADIANCE_MOE_Q128W=0/1`): `moe_gemm_ggml` family **833.1 → 700.1 ms per 6 144-token chunk
  (−133.0 ms, −15.96 %)** (goal ≥15 % met; stretch ≥25 % missed). Hot row was gate_up iq2
  (517.7 ms, 36 calls, 14.38 ms/call): 517.7 → 435.0 (−15.98 %); down iq2 250.2 → 213.9
  (−14.51 %); gate_up iq3 43.7 → 34.3 (−21.51 %); down iq3 21.6 → 16.9 (−21.76 %). Unprofiled
  paired 130k `prompt_ms` 65 562.3 → 62 498.4 (**−4.67 %**; batch1 65 348.6 → 62 490.1, −4.37 %),
  on-arm 62.50 s (stretch ≤63 s met on this window's 65.6 s base, which already included 145's
  indexer win from 73.7 s); 22k `prompt_ms` 10 928.2 → 10 356.9 (**−5.22 %**; on arm stable
  10 373/10 357) — no >2 % regression.
- **Exactness/kbench:** rec93b_prefill **16/16**, rec97_nax_i8 **4/4** at worst rel_l2
  **1.886e-2** (same as slice-137 q128; moe tol 3e-2) — the existing prefill fixtures run the i8
  MoE row (no new `.rkb` needed). Floors: rows_ggml 22/22 1.824e-6, rec78 40/40 4.418e-5,
  rec91c_attn_m3 56/56 1.404e-4, rec91c_attn 144/144 4.236e-4, rec74 29/30 (pre-existing mhc_mix
  exact fail, same with `Q128W=0`/`Q128=0`) + `--op index` 10/10 exact, rec113 8/8 1.652e-5,
  rec116 8/8 7.785e-5, rec121 8/8 5.307e-5, rec140 12/12 5.307e-5, rec141 14/14 1.952e-4.
  Determinism: spec-ON greedy content md5 varies per fresh boot (established 132/135/138/145;
  here same-env off arm gave `b4892c85…` vs `cc6c3a48…` at 130k across two boots); in batch 2
  both arms matched 22k `b4892c858d370a8376d9c5674ed8e573` and 130k
  `cc6c3a485fa86b62502238edffc13963`; batch 1 matched 22k `757acf6a6c24448cfc3037589952e11d`,
  130k differed. No `tools/bench146.mm`; real-shape row evidence is the committed `.metal` + the
  engine per-op profile row (commands in the report).
- **Gate:** code commit `1a22c182` gate **`61ed0ccee8819a3a` PASS** (build-host 669.4 s (197 tests, 2 skipped); build-mac 4.97 s; smoke-mac `radiance-on-mac-ok`; evidence `2026-12-27T06-42-40-308Z-radiance-mac-61ed0ccee8819a3a.json`).
- Mac state left: `:8020` dead, `:8000` daily restored and smoked, shared tree built from branch,
  lease `mac_free_146` touched; no merge; fork pushed without `-f`.
