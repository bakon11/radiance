# 175 — fold split-pcn (MET): last decode lever; 16-head decode TG dropped (0 %)

**Branch:** `night/175-decode-last1` · **Base:** `main` @ `c50d6b52` (rc4 + 167..174 + 165b)
**Rollback:** `RADIANCE_FOLD_SPLITPCN=0` restores the base fold (`ds_pcn_mix_qfw`, grid 56).
**Dropped:** 16-head decode attention TG (`ds_attn_dec_sgmm_h16`) — measured 0 % (s16) / +0.25 ms
slower (s10) unprofiled; removed from the tree (no dead flag).

## Result (bar met, honest drift)

New Metal kernel `ds_pcn_mix_qfs4` (libr4d/r4d_ds41_attn.metal, launcher
`r4d_ds41_attn_metal.mm`, slice 170 prototype): the per-row post+collapse, sum-of-squares and
rmsnorm `pcn` phase is split across **4 threadgroups a row** (grid `rows*4 + rows*NQ`, scratch
stride `Q+9`), each owning a fourth of the columns; the last slice turns the 4 ss partials into
`rstd` and raises the row flag, every slice then writes `y` over its own range; the 13 q TGs a row
are unchanged. The ss sum is fused into the collapse loop (no second x read).

- Fold family, same-build profile-ops pair (20 steps, `~/m175/prof_base.log` /
  `prof_fold_final.log`, 77 calls/step): **2.17 → 1.81 ms/step (−17 %, −0.37 ms)**, 24.8 µs/call;
  prototype predicted −0.27 ms (unfused); the fused pass recovers ~0.1 ms more.
- Quiet `:8020` same-build paired A/B (doc probe 2346 tok greedy 120 × 5 fresh reps, cache 0,
  `~/m175/out_ab3`, one boot/arm, env `RADIANCE_FOLD_SPLITPCN` 0 vs 1):

| rep | base step ms / tok/s / tok/step | fold step ms / tok/s / tok/step | paired step | md5 base / fold |
|---:|---|---|---:|---|
| 1 | 43.8 / 60.85 / 2.67 | 43.7 / 62.40 / 2.73 | −0.1 ms | 92257d74 / 1b1b67d8 |
| 2 | 44.5 / 61.26 / 2.73 | 44.1 / 61.82 / 2.73 | −0.4 ms | 53010bc8 / 53010bc8 |
| 3 | 44.3 / 60.13 / 2.67 | 44.0 / 61.99 / 2.73 | −0.3 ms | 93ae9b85 / 9c822969 |
| 4 | 44.6 / 61.19 / 2.73 | 44.0 / 64.93 / 2.86 | −0.6 ms | 53010bc8 / 79b4d28e |
| 5 | 44.6 / 62.61 / 2.79 | 44.1 / 63.31 / 2.79 | −0.5 ms | 53010bc8 / 53010bc8 |
| median | **44.5 / 61.19** | **44.1 / 62.40** | **−0.4 ms (−0.9 %)** | |

Step **−0.4 ms median** (per-rep −0.1/−0.4/−0.3/−0.6/−0.5; ≤ −0.35 bar met), decode **+1.98 %
block median** (paired per-rep +2.55/+0.91/+3.09/+6.11/+1.12 %, median +2.55 %; ≥ +0.8 % bar met).
tok/step is equal on 3/5 reps (2.73/2.73, 2.67→2.73, 2.79/2.79); reps 1 and 4 gain one extra
accepted draft (44→42/43 steps) because the bf16 drift below changes the text.

**Drift (honest, deterministic):** split-pcn changes the f32 ss/rstd association only
(`out`/`x` bit-identical to base; `pre/post/comb` 0 diff on the 170 probe). On the doc probe:
reps 2/5 **md5 identical**; reps 1/3/4 diverge at a bf16 near-tie (rep 1 from char 131/393,
rep 3 from 354/396, rep 4 from 155/392) into a same-topic paraphrase — all 5 outputs coherent,
finish `length`. Reference `RADIANCE_FOLD_SPLITPCN=0` reproduces the base md5s
`92257d74/53010bc8/93ae9b85` exactly, and the fold row is deterministic across runs (same md5s
on every rerun).

## 16-head decode TG (dropped)

`ds_attn_dec_sgmm_h16` (256 threads, 8 simdgroups, 16 heads sharing the K/V threadgroup read;
per-head math and parts layout identical) was implemented + measured, then removed:
- s16 (same splits as base, 256 TGs = 4 waves vs 512 = 7 waves): profile attn family 1.85 ms
  vs base 1.85–1.86 ms — **0 %**, paired step +0.0 ms. The 256-thread TG takes ~1.75× the
  128-thread TG (MMA 2×), so 4 waves × 1.75 = 7 waves × 1 exactly.
- s10/s8 (plugin `attn_dec_splits_h16`, 160 TGs = 2 exact waves): profile-ops showed 1.47 ms
  (−21 %), but the unprofiled paired A/B was **+0.25 ms slower** (44.6/44.7 vs 44.5/44.3 on
  reps 2/3) — profile-ops syncs favour the larger TG, the real stream does not. Below the ≥3 %
  bar → dropped; no h16 code or flag remains in the tree.

## Verification

- Quiet paired `:8020` as above (`~/m175/out_ab3`, run170.py, 3+5 rep runs; base arm reproduces
  the 174 row-for-row).
- Profile pair same build (`~/m175/prof_base.log`, `prof_fold_final.log`): fold 2.18–2.21 →
  1.71–1.89 ms/step (median 1.81), 77 calls both; attn/moe families unchanged.
- Kbench: new fixture `data/kbench_rows/rec175_mhc_fold_split.rkb` (+ `.md`, 4 coverage ratchets,
  sha256 `5dd1793c…5ae830e`) recorded with `--record-rows` from `rec161_mhc_fold.rkb`; replay
  `--all-rows --coverage data/kbench_rows`: **6/6 pass**, worst rel_l2 **2.470e-03** on the split
  kernel (base arm 1.337e-07; bf16 y ulp flips from the rstd association). All fixtures replay
  pass counts identical base vs fold: rec113 8/8, rec116 8/8, rec121 8/8, rec122 64/64,
  rec138_fuse 14/14 (5.965e-05 → 3.611e-03), rec138_pcn_hc3 4/4 (8.075e-08 → 2.749e-03),
  rec140 12/12, rec141 14/14, rec145 80/80, rec148 92/92, rec155 48+55+48+156, rec158 14/14,
  rec160 1256/1298 same 42 pre-existing fails, rec161 6/6 (1.051e-07 → 4.691e-03), rec78 40/40,
  rec93b 16/16, rec97 4/4; `data/kernels.rkb --no-ref --strict` 179/180 same 1 both arms.
- Smoke (`~/m175/smoke170.py`, final build, fold on): caps chat/tools/reasoning/grammar/image/
  logprobs true; 4 docs coherent (KV cache, quantization bullets, prefix caching, MoE router) +
  image `Red`.
- Gate: **40d73cb0be4845f2 PASS** on `497714fe` (build-host 70.8 s first run hit the known ccache `__FILE__` trap on text/quant/recipe_test .o; rebuilt those with `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate 27.9 s: build-mac 5.2 s, smoke-mac `radiance-on-mac-ok`). Docs digest commit is re-gated on the final tip.

## Files changed

- `libr4d/r4d_ds41_attn.metal`: `ds_pcn_mix_qf_fin` templated on TAIL; `ds_pcn_mix_qfw_body`
  templated on SPLIT with the 4-slice pcn path (fused ss); new kernel `ds_pcn_mix_qfs4`.
- `libr4d/r4d_ds41_attn_metal.mm`: pipeline `P_PCN_MIX_QFS4` (`"ds_pcn_mix_qfs4"`), launcher
  fold path gated `RADIANCE_FOLD_SPLITPCN` (default on, `=0` base `ds_pcn_mix_qfw`), scratch
  `rows*(Q+9)`.
- `data/kbench_rows/rec175_mhc_fold_split.rkb`, `rec175_mhc_fold_split.md`,
  `kbench_rows_rec175_mhc_fold_split_{libr4d,libref,glm,spechub}.txt`.
- Artifacts `~/m175/` (`cfg_base.yaml`, `cfg_prof.yaml`, `arms_ab.json`, `out_ab`, `out_ab2`,
  `out_ab3`, `prof_base.log`, `prof_fold.log`, `prof_fold_final.log`, `prof_attn*.log`,
  `smoke170.log`, `smoke_out.json`). `:8020` killed, daily `:8000` left down, `:8010` untouched.
