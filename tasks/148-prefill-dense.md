# 148 — long-context prefill: dense family + chunk tails

**Status:** done · **Size:** M · **Base:** `mac/metal` @ `21e556af` (rebased clean onto `7638990b` merge 151, no conflicts) · **Branch:** `night/148-prefill-dense`

## What

At 130k the 21-chunk prefill is ~69 s; dense families per 6 144-token chunk: `gemm_nt_ggml`
382–386 ms (~8.0 s, 11 %) + `gemm_nt_f32` 196 ms (~4.1 s, 6 %) + `mhc_mix` 124 ms. 131–137 already
landed `gg_nax_dense_i8_q128` (per-128-K scales + K=128 int8 matmul2d; family 590.8 → 388.1 ms)
and dense prefill is after the scale/apply (was 70–75 % of `gemm_nt_ggml` before q128). The doc
prompt is also split 2337 = 2304 + 16 + 17 by the scheduler and the two tails pay full tiles.

Research (rc2-roadmap): llama.cpp #35657 (Q4_K `mul_mm_tensor` KS=64 + uint SWAR dequant),
#35281 (narrow-B tensor GEMM for N=9..64), #34165 (unified-memory blit fast path), BaseRT/Metal 4
tensor ops on M5 NAX (arxiv 2607.19438); mlx-serve #1605 wider dense/hc kernels.

**Goal: cut dense prefill (`gemm_nt_ggml` + `gemm_nt_f32`) at the 130k chunk ≥12 % (stretch ≥20 %)
without regressing 22k >2 %, by the tip profile's hot piece — wider NAX/int8 tile, KS-split
apply, SWAR dequant, or the 16/17-token tail path. Profile first; re-measure, do not trust a
stale row. (mhc 124 ms/chunk is a separate slice only if dense hits its bar easily.)**

## How

1. Quiet `:8020` profile 130k at your base (`profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`,
   `max_tokens 4`, spec ON): per-call rows of `gemm_nt_ggml` / `gemm_nt_f32` in one chunk (M, N,
   K, call count) and which band hits int8 q128 vs bf16.
2. Bench the lever standalone at the real shape (committed `.metal` + command in report), wire
   with env rollback knob (default on), gates keeping decode/small bands on the old kernel.
3. Quiet `:8020` A/B 130k + 22k check (paired same window), kbench floors (`rows_ggml`, `rec78`,
   `rec91c_attn` 144/144, `m3` 56/56, `rec74 --op index` 10/10, `rec93b`, `rec97`, `rec113`,
   `rec116`, `rec121`, `rec140`, `rec141`); new kernel owes a kbench fixture (worst rel_l2 quoted).
4. Report `docs/reports/148-prefill-dense.md`, Result in this file, one MEMORY.md line, gate PASS
   on pushed tip, push `fork night/148-prefill-dense`, **no merge**.

## Acceptance

- Dense prefill family −12 % at 130k vs same-window base (stretch −20 %); 22k no regression >2 %;
  whole 130k `prompt_ms` improved; kbench floors; new fixture; determinism recorded.

## Stretch (not acceptance)

- 130k `prompt_ms` ≤ 64 s.

## Harness

- **fact 2035: `:8000` daily DOWN while any `:8020` serves.** Stop listener
  (`lsof -tiTCP:8000 -sTCP:LISTEN`), keep down whole window, restart once at end from daily copy:
  `RADIANCE_BIN=$HOME/ai/src/radiance-mac-daily/build/bin/radiance bash scripts/mac/serve-mac-daily.sh 8000`
  (~50 s; /v1/models 200; smoke `Reply with exactly: back online.`).
- `:8020`: temp copy of `deploy/mac/mac-daily.yaml`, `sed -i '' -E 's/^([[:space:]]*)port: [0-9]+/\1port: 8020/'`,
  `~/ai/src/radiance-mac/build/bin/radiance --config <tmp>` background, poll /v1/models ≤360 s, kill
  by PID. Shared tree `~/ai/src/radiance-mac`; `MAC_SRC=ai/src/radiance-mac bash scripts/mac/mac-build.sh`;
  check `radiance-home` in the daily yaml after any rsync.
- kbench: `build/bin/rad-kbench --home build/radiance_home --fixture <rkb> --all-rows [--report]`.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo <worktree>`
  (`text_test`/`quant_test`/`recipe_test` `__FILE__` trap → `CCACHE_DISABLE=1` those `.o`, re-gate).
- **LEASE: poll `/home/don/.hermes/cache/scratch/mac_free_147` (60 s) before ANY Mac work; host
  work first; touch `mac_free_148` when completely done (server killed, daily restored).**
  Rebase onto mac/metal on a clean tree before your Mac turn if the tip moved; abort on conflict
  and note it. `git push` alone in its terminal call, no `-f`.
- **DEADLINE 06:00 CST 2026-12-27 (hard): report + gate + push by 05:30 CST. If your Mac turn
  starts after 04:00, do the smallest complete lever and report; if the lease flag hasn't arrived
  by 04:30, note blocked, touch your flag, report.**
- Do NOT cite TensorFold. Commit early.

## Result

- Row bench `tools/bench148.mm` on committed `libr4d/r4d_ds41_dense.metal` (sha256 `db017c6d…`): bf16-W compressor shape 20.418 → 1.337 ms (15.28×, rel_l2 6.188e-07), router bf16 7.683 → 0.389 (19.73×), f32-W router shape 7.666 → 0.432 ms (17.73×, rel_l2 2.133e-04); 8 shapes, nonfinite 0.
- Quiet `:8020` profiled paired A/B at 130k (fresh 130 064 tokens; `RADIANCE_DENSE_F32_NAX=0` base c0 vs default b1, same build, `:8000` down): dense family (`gemm_nt_ggml`+`gemm_nt_f32`) mean per 6 144-token chunk **848.52 → 587.89 ms, −30.72 %** (`gemm_nt_f32` 275.82 → 21.95 ms −92.04 %; `gemm_nt_ggml` 572.70 → 565.95 flat) — **acceptance ≥12 % and stretch ≥20 % met**. Profiled `prompt_ms` 82 832.9 → 77 247.0 ms (−6.75 %); unprofiled clean pair 82 671.3 → 77 400.3 ms (−6.38 %; one base read 91 330.0 ms at 193.01 GiB `already held` reported separately). Stretch `prompt_ms` ≤64 s **not met**.
- 22k profiled pair 14 599.2 → 12 446.7 ms (faster; no >2 % regression). Determinism: 3 identical greedy 22k requests in one process → same md5 `b4892c858d370a8376d9c5674ed8e573`; same md5 on base and lever unprofiled at 130k (f32→half router rounding did not move the completion).
- Kbench floors all pass: rows_ggml 22/22, rec78 40/40, rec91c_attn 144/144, rec91c_attn_m3 56/56, rec74 `--op index` 10/10, rec93b 16/16, rec97 4/4, rec113 8/8, rec116 8/8, rec121 8/8, rec140 12/12, rec141 14/14 (worst rel_l2 quoted in report).
- New fixture `data/kbench_rows/rec148_dense_f32.rkb` (46 cases, sha256 `9848272e…`): `--all-rows` **92 checked, 92 passed, worst rel_l2 2.640e-04**; rollback `RADIANCE_DENSE_F32_NAX=0` 92/92 worst 1.857e-06 (fixture distinguishes the new path); recording's own container check 23/23 rel_l2 2.071e-04.
- Gate **`f15c78fac253d25e` PASS** on `88b4b613` (build-host 145.1 s, build-mac 5.1 s, smoke-mac `radiance-on-mac-ok`; evidence `/home/don/llms/research/harbor/.harbor/evidence/2026-12-27T14-25-01-060Z-radiance-mac-f15c78fac253d25e.json`); report `docs/reports/148-prefill-dense.md`; push `fork night/148-prefill-dense`; no merge; `:8020` killed, `:8000` daily restored+smoked; `mac_free_148` touched.
