# 161 — single-stream decode step budget at M=4: measure it unperturbed, then cut the biggest item

**Status:** merged · **Size:** M · **Base:** `mac/metal` @ `f5a03ba7` (after 160 merge) · **Branch:** `night/161-decode-step-budget` (tip `3eb1f9f1`, review `2026-12-28T04-38-04-628Z-night-161-decode-step-budget-1798428878148.json` merge, merged `d7886517` → `4880e4a2`, gate `946c4af9bc1cb1ff`)

## What

RC3 item 2: single-stream decode **58.6 tok/s → 70+**. What we know:

- Step time at the daily M=4 verify band ≈ **51 ms**, ~2.67 tok/step → ~19 ms/token (157's
  lawless-3 A/B: 52.25 and 43.95 tok/s on two probes).
- The profiler path (`profile-ops: true` + `RADIANCE_PROFILE_EVERY=1`) **disables drafting** on
  this build (1 tok/step; 158 tokens → 158 tables), so the M=4 verify band has never been
  attributed per family; at M=1 (no drafts) step is ~23–27 ms with a ~20 ms "outside the families"
  remainder (151), and attention at M=4 is only ~2.5 ms (157). Attention avenue is closed (156
  reverted); MoE at M=4 estimated 7–13 ms.
- The 160 profile method does not apply to decode (prefill only).

**Goal:** get an unperturbed marginal-cost map of the 51 ms verify step, then cut the largest
resolvable item. Target ≥ +5 % decode (≥ 61.5 tok/s; stretch +10 % / 65+; 70 is the RC3 goal but
not this slice's bar). NO-CHANGE with the map is a valid result if nothing is resolvable in time.

## Method (pick and combine)

1. **Marginal cost by flag ablation (unperturbed, preferred):** on quiet `:8020`, same build,
   paired arms that turn one family's rollback flag off and back on, same greedy probe (120 tokens
   × 3 reps, fresh prefix): e.g. `RADIANCE_MOE_SLOTS=0`, `RADIANCE_MOE_SLOTS_WIDE=0` (no-op at
   M=4), the dense/attn/mhc rollback flags (`RADIANCE_DENSE_F32_NAX=0`, `RADIANCE_MHC_*`,
   `RADIANCE_ATTN_*`, `RADIANCE_DENSE_BF16_NAX=0`, `RADIANCE_MHC_WIDE_R2=0`), `--spec-ngram`/draft
   flags off to see the draft share. Δ step ms per family = its marginal cost (a disabled family
   may take a slower path — report both direction signs carefully; it bounds, not exact).
2. If a flag is a bad proxy, time per-op with the engine's own timing hooks **without**
   profile-ops' sync (read `core/diag/*` and `core/engine*.cpp` for an existing optional per-op
   timer; the bug that profile-ops stops drafting at M>1 may itself be a 3-line fix in the profile
   path — if so fix it, it is a measurement-tooling win).
3. Then pick the biggest family that has a real lever (not attention: closed): candidates are the
   MoE slot GEMV at M=4 (cnt templates / 2-row register sharing / q128 decode tile) or the
   20 ms non-family host work (encode/dispatch/commit count, per-layer syncs, batch build,
   sampling) — whichever the map says actually costs.
4. Implement ONE lever with a rollback env flag; measure paired quiet `:8020` A/B (flag off vs
   default, same build/probe): **≥ +5 % tok/s (stretch +10 %), step ms down, tok/step unchanged
   ±2 %**, greedy outputs coherent (+ md5 if exact), kbench rec161 fixture if a kernel changed
   (bit-exact or bounded rel_l2), decode L1 unchanged elsewhere.

## Acceptance

- Marginal-cost table (family / flag / Δstep ms / Δ tok/s / direction caveat) in the report.
- One lever (or honest NO-CHANGE), paired A/B numbers, quality/exactness notes, rollback flag.
- Report `docs/reports/161-decode-step-budget.md`, Result in task file, one `MEMORY.md` line,
  gate PASS on final tip, push `fork night/161-decode-step-budget` (own call, askpass, no -f).
  **No merge.**

## Files (bounded)

- `libr4d/r4d_ds41_*.metal` / corresponding `_metal.mm` launcher for the chosen lever,
  `core/*` only if the lever is host glue, `tools/bench161.mm` only if needed, rec161 fixture +
  ratchets if a kernel changed, report/task/MEMORY.

## Harness (same as 155–160)

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is DOWN now (parent left it
  down) — leave it down. Never touch `:8010`. One engine at a time; `ps -axo
  pid,etime,%cpu,command | grep -E 'bench|bin/radiance'` before arms.
- Build: `scripts/mac/mac-build.sh` from the worktree (rsyncs --delete to `~/ai/src/radiance-mac`).
- `:8020` from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, sed `radiance-home:` to your
  `build/radiance_home`), started from a script file with nohup (terminal rejects `&` in
  foreground); poll `/v1/models`; kill by PID. Artifacts `~/m161/`.
- Gate on final tip: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: if ONLY text/quant/recipe/trigger
  tests fail, rebuild those `.o` with `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate.
- `fork` = GitHub; askpass handles github.com; verify `ls-remote fork
  refs/heads/night/161-decode-step-budget` == `rev-parse HEAD`. **Hard stop 100 min**: if the
  lever is not converging at 70 min, land the map + NO-CHANGE with gate+push.

## Result

**MET — paired decode +5.43 % tok/s (bar ≥ +5 %; stretch +10 % / 65+ not reached), step ms
−5.1 %, tok/step preserved, coherent greedy outputs, rec161 fixture.**

- **Marginal-cost map (unperturbed, quiet `:8020`, same build, paired arms, doc probe 2346 tok
  greedy 120 × 3 fresh-prefix reps, cache 0, one boot/arm):** step is **not** host-bound:
  `RADIANCE_STEP_TIMING=1` puts ~5 ms in all host phases and ~47 ms in the GPU-wait/draft phase;
  profiled M=4 verify band (`profile-ops` + `RADIANCE_PROFILE_EVERY=1`; acceptance breaks,
  drafts 3/step accepted 0, but rows stay M=4) = **941 launches/step, kernel 15.8 ms + GPU
  inter-launch wait 35.5 ms (≈ 37.7 µs/launch) = 51.3 ms ≈ unprofiled 50.8**. Kernel families:
  MoE gated 6.69 ms (40, ~875 GB/s) + MoE down 3.22 (40, ~910 GB/s) + **`mhc_post_collapse_rmsnorm_fold` 4.78 ms**
  (77 calls, 62 µs/call, ~200 GB/s → latency-bound) + rope 2.03 (40) + attn 1.81 (43) + logits
  1.69 (2) + drafter `moe_gemm_q` 1.55 (6) + `gemm_nt_ggml` 1.13 (95) + embed host 0.82 (2) etc.
  Flag ablation (Δstep ms / Δtok/s vs base 50.8 ms / 53.73): `RADIANCE_MOE_SLOTS=0` +0.3 / −0.8 %;
  dense+MHC+MoE prefill gates (`DENSE_F32_NAX=0 DENSE_BF16_NAX=0 MHC_WIDE_R2=0 MOE_SLOTS_WIDE=0`)
  −0.1 / −1.1 % (no-op at M=4); `ATTN_DEC_VEC=0` +0.2 / −0.4 %; `ATTN_DEC_SPLIT=0` +1.9 / −1.4 %
  (old 4-split); `DEC_FUSE=0` +1.2 / −3.0 %; `DEC_FUSE2=0` −0.3 / +0.1 %; `GG_NARROW=1` +4.2 /
  −7.8 %; draft off (M=1) 38.7 ms / 26.06 tok/s / **1.01 tok/step** (draft costs +12.1 ms/step,
  buys 2.73× tok/step → 2.06× tok rate; md5 same as base r1/r3). The "20 ms non-family
  remainder" is the GPU launch-gap total, not encode/commit/sync.
- **Lever:** `mhc_post_collapse_rmsnorm_fold`'s `ds_pcn_mix_qf` had 100 q TGs each running an
  80-column serial atomic-out + fn scan. New **`ds_pcn_mix_qfw`** (`r4d_ds41_attn.metal`,
  `_metal.mm`, `RADIANCE_MHC_FOLD_WIDE` default on / `=0` = old 256-thread kernel): 512
  threads/threadgroup (16 warps), **2 q's per TG** (grid 56 TGs at rows=4), 4-column unroll.
  Fold family **4.74 → 1.97 ms/step (−58 %)**. Not bit-exact by design (16 warp partials,
  512-thread pcn chains); rejected arms: 256-thr QPT=5 (5.43 ms), 256-thr 4-way unroll
  (3.01 ms, bit-exact, +3.3 % — superseded), 512-thr QPT=1 (2.38 ms), 1024-thr (2.72 ms).
- **Paired quiet `:8020` same-binary A/B (doc probe ×3, cache 0):** rollback off
  50.0/50.8/50.7 ms, 54.53/53.71/53.76 tok/s, 2.73 tok/step; default 47.5/48.1/48.1 ms,
  58.81/56.66/56.68 tok/s, 2.73 (rep1 2.79). **Step −5.1 % (med 50.7 → 48.1), tok/s
  +7.85 / +5.49 / +5.43 % paired, +5.43 % block / +5.49 % paired median; tok/step medians 2.73
  → 2.73 (within ±2 %).** Code probe 2660 tok ×2: step 49.7/50.3 → 47.3/47.8 ms (−4.8/−5.0 %),
  tok/s noisy from acceptance. Outputs coherent all reps; md5 new `53010bc8/53010bc8/98cd8ee3`
  vs off `53010bc8/21ec09a9/53010bc8` (non-exact; rollback restores exact old md5s).
- **Kbench:** rec138_pcn_hc3 4/4 8.075e-8, rec138_fuse 14/14 5.965e-5, new
  `data/kbench_rows/rec161_mhc_fold.rkb` (+.md/coverage) 6/6 worst rel_l2 1.051e-7
  (`ds_pcn_mix_qfw grid=56 tg=512`); all floors pass (rec78 40/40, rec113/116/121/140/141/158,
  rec122 64/64, rec145 80/80 exact, rec148 92/92, rec155 ×4 307/307, rec93b/rec97 4–16/16,
  kernels.rkb 901/904 same 3 pre-existing).
- Report `docs/reports/161-decode-step-budget.md`; artifacts `~/m161/` (host
  `~/.hermes/cache/scratch/m161/`); gate **70b3d5461baff5f7 PASS** on 3a6d058d (build-host 22.5 s after ccache text/quant/recipe
  rebuild, build-mac 5.1 s, smoke-mac ok; docs-only follow-up re-gated final tip); `:8020` killed, `:8000` left
  down, `:8010` untouched; no merge.
