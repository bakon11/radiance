# 170 — decode kernel: row-shared `mhc_post_collapse_rmsnorm_fold` (NO-CHANGE with measured map)

**Branch:** `night/170-fold-rowshare` · **Base:** `main` @ `6f9355bd` (rc4 + 167 + 168 + 168b + 169)
· **Status:** NO-CHANGE — no code landed (`libr4d` reverted to base; branch tip = base + docs).

**Verdict: NO-CHANGE with the measured map.** Bar (fold family ≥ 35 % faster, step −0.8 ms or more,
decode +1.5 %) missed. The task premise — 4× `fn` re-read (608 → 152 MB/step) is the fold's
bottleneck — is **falsified by measurement**: on this M5 Ultra the `fn` load costs ~0 (fn-only
microbench == empty kernel, within noise; 1.97 MB f32 fits L2). Row-shared `fn` copies (R = 2/4)
are **slower** even when bit-exact: the fold is launch/occupancy-ramp + 4-row/latency bound, not
`fn`-bandwidth bound. The best kernel variant measured (split the 4-TG `pcn` phase across 2/4 TGs
per row) is **−13 %** at kernel level (0.0373 → 0.0326 ms/call bench), nowhere near −35 %; it also
changes the rmsnorm/dot-sum association (drift), so it was not landed as a bar-missing change.

## 1. Kernel structure found (`libr4d/r4d_ds41_attn.metal`, `r4d_ds41_attn_metal.mm`)

`mhc_post_collapse_rmsnorm_fold` (15-op, `n_t >= 15`, `dec_fuse_on`) runs
`ds_pcn_mix_qfw` (slice 161, `r4d_ds41_attn.metal:2258-2455`) when `rows <= 8 && hc <= 4`, even
`out` width/row stride and 4-byte aligned `out`; otherwise `ds_pcn_mix_qf` (256-thr), `ds_pcn_mix`
(one TG a row), or the wide-row path (`rows > 8`). At the decode band (`M=4`, `n=5120`, `hc=4`,
`iters=20`): `Q = hc*(hc+2)+1 = 25`, `QPT = 2` → `NQ = 13`; grid `rows*(1+NQ) = 56` TGs × 512 thr.

- **`grp < rows` (4 pcn TGs, one a row)**: 512 threads walk columns `i = tid; i < n; i += 512`
  (10 serial iterations at `n=5120`): read `h[hc][n]` (strided by `n`) and `xi`, compute
  `out[k*n+i] = bf16(sum_j comb[j][k]*h[j][i] + post[k]*xi[i])`, `x[i] = bf16(sum_k pre[k]*out)`,
  accumulate `ss += bf16(x)^2`; `wave_sum` → 16 warp partials summed in order → `rstd`; second
  10-iteration pass writes `y`; `threadgroup_barrier(mem_threadgroup|mem_device)`, flag
  `rowp[Q+1] = 1`.
- **`grp >= rows` (52 q TGs: 13 per row, 2 q's each)**: `tid0` spins on the row flag (device-scope
  flag; cross-TG readers must bypass L1 → atomic loads, slice 138-fix3); barrier; thread `c = tid`
  steps `c += 2048` with 4-column unroll: 4 × 32-bit **atomic word loads** of `out` (a word is 2
  bf16 columns; adjacent lanes load the same word twice), per `q < MIX` one f32 `fn[q*fp+c]` load,
  `acc += v*fw` (or `v*v` for `q == MIX`); `wave_sum` + 16 warp partials → `atomic_store` into
  `rowp[q*1]`; counter `rowp[Q]`; last q TG calls `ds_pcn_mix_qf_fin` (thread 0: read 25 partials,
  reset `rowp[0..Q+1]`, mix rstd from `tb[MIX]`, 8 `precise::exp` sigmoids, 4×4 softmax +
  `iters=20` alternating row/col normalisation, write `preout`/`post_out`/`comb_out`).
- **Scratch**: `mix_cnt_buf(s, rows*(Q+2))` (zeroed once, reset by fin each call).
- **fn geometry**: `[MIX=24][width=20480]` f32 = **1.966 MB**. Each of the 4 rows' 13 q TGs reads
  the full `fn` → 4 × 1.97 = **7.86 MB/call**, 77 calls/pass ≈ **605 MB/pass** (the task's 608 →
  152 MB/step figure). `out` rows are 4 × 40 KB; the 13 q groups read every word twice per group
  → 1.06 M atomic word loads/call (4.26 MB of 32-bit word loads), ~2.1 MB of distinct `out` bytes.

## 2. Measured decomposition (Mac M5 Ultra, 80-core GPU, Metal 4)

Artifacts `~/m170/`: `bench170_proto.metal` (all prototype kernels), `bench170.mm` (full fold
kernel old vs variants, `M=4 n=5120 hc=4 iters=20`, 5×20 dispatches median in one cb), `bench_q.mm`
(q-phase isolation at grid 52×512), logs `out/bench170.log`, `out/bench_q.log`. Empty-kernel
dispatch floor on this box is **~8–13 µs/call** (`bench_empty`: gx 17..212, tg 512 ≈ 9.5–14 µs,
noisy; `bench_q` empty 52 TG 8.1–13.2 µs), so every microbench number carries ~±2–3 µs run noise.

`bench_q` (q-phase only, grid 52 × 512 thr, several runs):
- empty **8.1–13.2 µs**; `fn`-loads-only **12.2–13.3 µs** (= empty within noise → fn reads free,
  cached in L2); `out`-atomics-only **15.7–15.8 µs**; old full q **18.3–20.9 µs**;
  4-row/KS4 q pattern **18.5–20.4 µs**.

`bench170` full fold kernel (one call, includes the ~12 µs dispatch floor):
- `old_qfw` **0.0370–0.0376 ms**; pcn TGs alone (`grid=rows`) **0.0174–0.0181 ms** → pcn ≈ 5 µs of
  real work; split-pcn slices + norm alone **0.0144–0.0147 ms**.
- rows nearly free in the old kernel (earlier `bench170` rows sweep: M=1 34.1, M=2 36.1,
  M=3 35.0, M=4 36.1 µs) → the 4× fn re-read costs ≈ 0 ms; the cost is per-TG latency/launch.
- Old `iters=20` vs `iters=0` in fin: 36.5 vs 35.4 µs → fin normalisation loop ~1 µs.

## 3. Candidate kernels measured (all `M=4 n=5120 hc=4 iters=20`, same build, bench A/B)

`MHC_DIFF` = count of differing elements vs `old_qfw` (`out`/`x`/`y` u16, `pre`/`post`/`comb`
u32) on the random probe; `MHC_TIME` = bench ms/call (includes ~12 µs dispatch floor).

| variant (kernel) | grid TGs | time ms | vs old | diff out/x/y | diff pre/post/comb |
|---|---:|---:|---:|---|---|
| `old_qfw` (base) | 56 | **0.0373** | — | — | — |
| row-share R=4, QPT=2, KS=1 (bit-exact, serial 4-row fin) | 17 | 0.0540 | +45 % | 0 / 0 / 0 | 0 / 0 / 0 |
| row-share R=4, QPT=2, KS=2 | 30 | 0.0436 | +17 % | 0 / 0 / 0 | 6 / 8 / 47 |
| row-share R=4, QPT=2, KS=4 (serial 4-row fin) | 56 | 0.0425 | +14 % | 0 / 0 / 0 | 5 / 7 / 43 |
| row-share R=4, QPT=2, KS=4 (per-row fin threads) | 56 | 0.0402 | +8 % | 0 / 0 / 0 | 5 / 7 / 43 |
| QPT=3, KS=1 (bit-exact, 40 TGs) | 40 | 0.0376 | +1 % | 0 / 0 / 0 | 0 / 0 / 0 |
| QPT=4, KS=1 (bit-exact, 32 TGs) | 32 | 0.0397 | +6 % | 0 / 0 / 0 | 0 / 0 / 0 |
| QPT=3, KS=2 (76 TGs) | 76 | 0.0346 | −7 % | 0 / 0 / 0 | 6 / 8 / 47 |
| QPT=4, KS=2 (60 TGs) | 60 | 0.0353 | −5 % | 0 / 0 / 0 | 6 / 8 / 47 |
| out-word pair (1 atomic load a 2 bf16 cols, QPT=2, KS=1) | 56 | 0.0378 | +1 % | 0 / 0 / 0 | 10 / 5 / 51 |
| split pcn 2 slices/row + per-slice ss/rstd/y TGs | 60 | **0.0330** | **−12 %** | 0 / 0 / 0 | 0 / 0 / 0 |
| split pcn 4 slices/row | 68 | **0.0326** | **−13 %** | 0 / 0 / 0 | 0 / 0 / 0 |
| split pcn 8 slices/row | 84 | 0.0352 | −6 % | 0 / 0 / 0 | 0 / 0 / 0 |

The KS=1 row-share 0.0540 is the first prototype run (bit-exact, all diffs 0); `rowshare_KS2/4`,
`qpt*`, `pair`, `splitpcn*` rows are full valid runs from `out/bench170.log`. `out/x/y` stayed
diff 0 in every row-share run (pcn is per-column identical).

- **Bit-exact candidates**: row-share R=4 KS=1 (mix diff 0 when valid), QPT=3/4 KS=1 (diff 0);
  none is faster than old (QPT3 +1 %, QPT4 +6 %, row-share +8–14 %). KS>1 / pairing / split-pcn
  keep `out/x/y` identical but change the dot-product / ss association: `pre/post/comb` drift a
  few ulp (6–10 / 4–8 / 43–51 of the 4/4/16 counts); split-pcn 2/4/8 showed `0` drift on this
  probe (y rstd association differs in principle).
- **Why row-share is not faster**: fn traffic drops 4× but fn was already free; per-TG work is
  unchanged (R=4 × KS=4 cancels), the 4-row atomic word pattern is no faster than 1-row, the
  4-row fin must run on 4 threads of one TG (serial 4-row tid0 loop cost ~10 µs — fixing it to
  4 threads recovered 0.054 → 0.040), and reducing TGs from 56 to 13–30 trades dispatch ramp
  (~0.25 µs/TG, empty 52 TG ≈ 8–13 µs, 32 TG ≈ 7.5–8 µs) for 4× per-TG work (old fold ≈ 12 µs
  dispatch + ≈ 5 µs pcn + ≈ 5–7 µs q work; grid-count optimum ~32 TGs is only ≈ −10 %).
- **Why split-pcn wins only 13 %**: the 4-TG pcn phase is ≈ 5 µs real (~4–5 µs of the 36 µs
  bench), splitting it 2–4 ways saves ≈ 3–5 µs; the q phase (≈ 5–7 µs over floor) and the
  ~12 µs 56-TG dispatch ramp are untouched. Even a perfect pcn phase (0 µs) only reaches −14 %.

## 4. Engine control (today's base build; quiet `:8020`)

Same build = base `6f9355bd` (code reverted to base before the run), daily `:8000` stopped (left
down), `:8010` untouched, one boot, doc probe 2346 tok greedy 120 tok × 3 fresh reps cache 0
(`~/m170/out_base`, `run170.py`):

| rep | prompt_ms | pred_ms | step_ms | tok/s | tok/step | draft | md5 |
|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 1193.2 | 2027.0 | **45.0** | 59.20 | 2.67 | 139/74 | `92257d74` |
| 2 | 1058.8 | 2009.7 | **45.7** | 59.71 | 2.73 | 136/75 | `53010bc8` |
| 3 | 1059.4 | 2048.7 | **45.5** | 58.57 | 2.67 | 137/74 | `93ae9b85` |

Identical to slice 167's base numbers (same md5s) — the control build reproduces 167 exactly. No
paired arm A/B was run because no candidate cleared the fold ≥35 % bar (and the branch carries no
code change); the bench A/B table above is the kernel-level evidence.

## 5. Exactness, quality, artifacts

- No MSL/build math change landed → no new rec170 fixture; kbench `rec161_mhc_fold.rkb` on the
  base build: **6 checked, 6 passed, worst rel_l2 1.051e-07** (`ds_pcn_mix_qfw grid=56 x 1 tg=512`),
  unchanged; floors untouched. If the split-pcn or KS candidates were landed, rec170 fixtures +
  floors would be required (out/x/y identical on probe, pre/post/comb few-ulp drift for KS>1).
- Smoke (base build, `:8020`): caps `chat/tools/reasoning/grammar/image/logprobs` true; 4 doc
  prompts coherent (KV cache, quantization bullets, prefix caching, MoE router one-liner) + image
  "Red" (`~/m170/smoke170.log`, `smoke_out.json`).
- Rollback: none needed (code reverted to base); no env flag left in tree.
- Artifacts `~/m170/` (`bench170.mm`, `bench170_proto.metal`, `bench_q.mm`, `bench_empty.mm`,
  `out/bench170.log`, `out/bench_q.log`, `out_base/`, `smoke170.log`, `smoke_out.json`,
  `run170.py`, `cfg_base.yaml`, `arms_base.json`). `:8020` killed, daily `:8000` left down,
  `:8010` untouched.
- Gate: **c1026e2701c1b7ee** `radiance-mac` PASS on the final docs tip (see ledger; tested tree =
  base code + this report/Result/MEMORY; docs-only follow-up re-gated on the final commit).
