# 143 — direct step-time bench of the `mhc_mix` decode family on the current tip

**Slice:** 143 · **Branch:** `night/143-decode-mhc-stepbench` · **Base:** `mac/metal` @ `e6b2547d` (138-fix3) · **Date:** 2026-12-26

**Result:** landed the rerunnable bench `tools/bench_mhc_step.mm` (compiles `libr4d/r4d_ds41_attn.metal`
and `libr4d/r4d_ds41_dense.metal` directly, no radiance build) and measured the real decode shape
`M=6, n=5120, hc=4, iterations=20, hc_eps=1e-6` on the current tip: **106 mhc ops / 106 launches
per steady spec-ON step = 5.87 ms/step (11.6 % of 50.4 ms)**. The mix-bearing calls are **86
calls / 86 launches / 5.42 ms whole-call (10.8 % of 50.4 ms)**: 9 standalone `mhc_mix`
(`ds_mhc_mix_qf`) 1 launch each, and **77 `mhc_post_collapse_rmsnorm_fold` calls** (`ds_pcn_mix_qf`;
the fold owns the mix). The other **20 calls** are 4 plain `mhc_post_collapse_rmsnorm`
(`ds_mhc_post_collapse_norm`), 8 `mhc_collapse_rmsnorm` (`ds_mhc_collapse_norm`), 5 `mhc_post`
(`ds_mhc_post_bf16`), 3 `mhc_contract` (`ds_mhc_contract_bf16`), all 1 launch; 0.44 ms/step.
Against 112's 86 calls / 172 launches / 0.0532 ms/call / 4.58 ms (5.8 % of 78.2 ms): the attributed
pure-mix share is **3.72 ms (−0.86 ms, −18.8 %)** after subtracting the plain-pcn kernel
(0.0221 ms) from the 77 fold calls; the like-for-like old split chain reruns at 0.0514 ms ×86 =
4.42 ms, so the fold accounts for −0.70 ms (−15.8 %). Whole-call mix-bearing time is flat
(5.41→5.42 ms at these shapes; old chain 77×0.0643+9×0.0514=5.41) because fold calls now include
the post-collapse work and `ds_pcn_mix_qf` is 1.3 µs slower than the 3-launch chain at M=6 (138's
known risk) while saving 86 launches. 141's attention/q_b/gated folds do not touch mHC; they moved
the step baseline 78.2→50.4 ms (total launches 1094→941, launch probe 808/11/122 at this tip).
No kernel/config change; bench diff 0 on every compared output.

## Method / exact commands

- Bench source **`tools/bench_mhc_step.mm`** (committed), header carries the build/run commands:
  ```
  clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
    tools/bench_mhc_step.mm -o /tmp/bench_mhc_step
  /tmp/bench_mhc_step libr4d/r4d_ds41_attn.metal libr4d/r4d_ds41_dense.metal 6
  ```
  (optional last arg `rows=4` for the daily M=4 verify band). It builds both repo `.metal`
  libraries directly (`sha256` at base: attn `ce15b696…`, dense `7526d166…`), uses random
  shared buffers, one command buffer per round, 5×20 pre-warm dispatches per path, then median
  over 5 rounds of 20 repeated dispatches. Timing is commit→completed per call. Cold first
  dispatches read ~2× (0.089 vs 0.045 ms), hence the warm-up; the old split chain otherwise
  matches 112's 0.0532 ms (this bench rerun reads 0.0514 ms).
- Run log: Mac `~/m143/bench_warm_2.log` (M=6; three repeat runs within 0.5 µs) and
  `~/m143/bench_warm_m4.log` (M=4). Exactness lines printed by the bench: `MHC_DIFF mix
  pre=0 post=0 comb=0`, `MHC_DIFF pcn_mix out=0 x=0 y=0 pre=0 post=0 comb=0` (M=4 identical).
- Per-step counts: `~/m143/prof.log` (Mac, current tip build, `--profile-ops`,
  `RADIANCE_PROFILE_EVERY=1`, `RADIANCE_LAUNCH_PROBE=1`; doc 2337 prompt, max_tokens 4, spec ON,
  `:8020`; profiled—timings not used). One steady-step delta (profile dump block 1→2, 941 total
  launches) reads `mhc_post_collapse_rmsnorm_fold 77/77`, `mhc_mix 9/9`,
  `mhc_post_collapse_rmsnorm 4/4`, `mhc_collapse_rmsnorm 8/8`, `mhc_post 5/5`,
  `mhc_contract 3/3` (calls/launches). Launch probe at this tip: **808** pass 0 + **11** pass −1
  + **122** pass 1 = **941 launches** (matches 141). The 112-era arm had `mhc_mix` 86 calls ×2 =
  172 launches; 138 folded 77 of the 86 mixes into the pcn call and made the 9 remaining one
  launch, so the mhc launch count is 106 here vs 277 old (172 mhc_mix + 81 pcn + 16 collapse +
  5 post + 3 contract), −171 launches (matching 138's launch cut).
- Step denominator and old number: **50.4 ms** quiet spec-ON from `docs/reports/141-decode-fuse2.md`
  (best matched-content row 50.41–50.59 ms; quiet spec-ON is boot-dependent) and 112's **78.2 ms**
  quiet doc step for its 5.8 % share.

## Measured rows at M=6, n=5120, hc=4, iterations=20 (median 5 rounds, warm)

| op / current kernel | calls/step | launches/call | launches | ms/call | ms/step | % of 50.4 |
|---|---:|---:|---:|---:|---:|---:|
| `mhc_mix` / `ds_mhc_mix_qf` (138) | 9 | 1 | 9 | 0.0447 | 0.402 | 0.80 % |
| `mhc_post_collapse_rmsnorm_fold` / `ds_pcn_mix_qf` (138/138-fix3) | 77 | 1 | 77 | 0.0652 | 5.020 | 9.96 % |
| **mix-bearing subtotal** | **86** | 1 | **86** | 0.0631 wtd | **5.423** | **10.76 %** |
| `mhc_post_collapse_rmsnorm` (9-op) / `ds_mhc_post_collapse_norm` | 4 | 1 | 4 | 0.0221 | 0.088 | 0.18 % |
| `mhc_collapse_rmsnorm` / `ds_mhc_collapse_norm` (138) | 8 | 1 | 8 | 0.0331 | 0.265 | 0.53 % |
| `mhc_post` / `ds_mhc_post_bf16` | 5 | 1 | 5 | 0.0124 | 0.062 | 0.12 % |
| `mhc_contract` / `ds_mhc_contract_bf16` | 3 | 1 | 3 | 0.0094 | 0.028 | 0.06 % |
| **all mhc rows** | **106** | 1 | **106** | 0.0553 wtd | **5.866** | **11.64 %** |

Old-arm same-shape reference rows (benched in the same run): `mix_split` (old part_q+fin, 2
launches) **0.0514 ms**; old `pcn+mix` 3-launch (`ds_mhc_post_collapse_norm` + `ds_mhc_mix_part_q`
+ `ds_mhc_mix_fin`) **0.0643 ms**; plain 9-op pcn **0.0221 ms**. 112 quotes old `mhc_mix` 86
calls / 172 launches / **0.0532 ms/call** / **4.58 ms/step** / 5.8 % of 78.2 ms.

M=4 daily-band row (secondary): `mix_qf` 0.0453 vs `mix_split` 0.0508; `pcn_mix_qf` 0.0641 vs
`pcn_mix_split` 0.0654 (−1.3 µs, the fold wins at M=4 as 138 reported); mix-bearing whole
5.343 ms at M=4.

## Old 112 4.58 ms vs new, and the attribution gap

112 measured an `mhc_mix`-only row (86 calls ×0.0532). At this tip 77 of the 86 mixes are inside
`mhc_post_collapse_rmsnorm_fold`, so whole-call timing includes post-collapse+rmsnorm work that
112 counted elsewhere. Two defensible comparisons:

- **Attributed pure mix (apples-to-apples to 112's row): 3.72 ms/step**, −0.86 ms (−18.8 %)
  vs 112's 4.58. Method: 9×0.0447 + 77×(0.0652−0.0221)=3.721 ms (fold whole-call minus plain
  9-op pcn rate; old 4.58 → 4.42 on this bench's rerun of the split chain, so like-for-like
  gap is −0.70 ms / −15.8 %). Attributed to 138's **`ds_mhc_mix_qf`** (86 calls ×2 launches →
  the 9 remaining one launch each; 0.0532/0.0514 → 0.0447 ms/call, ~0.0067–0.0085 ms saved per
  standalone call) and **`ds_pcn_mix_qf` / `mhc_post_collapse_rmsnorm_fold`** (77 mixes folded
  into the pcn call: the mix's 154 launches removed, its incremental share 0.0532 →
  0.0431 ms/call). `mhc_collapse_rmsnorm`'s own fold `ds_mhc_collapse_norm` is the same 8 calls
  but 16→8 launches (8×0.0331=0.265 ms).
- **Whole mHC family at this tip: 5.87 ms/step (11.64 % of 50.4)**, of which whole-call
  mix-bearing is 5.42 ms; old same-shape chain is 5.41 ms (flat, +0.01 ms). The 86-launch cut
  for mHC mixes does not convert into row time because `ds_pcn_mix_qf` is **+0.9 µs/call slower**
  than the old 3-launch chain at M=6 (0.0652 vs 0.0643; 138's 1.3 µs risk, 77× ≈ +0.07 ms) and
  absorbs the 0.18 ms launch saving from the 9 qf calls. So "cheaper than 4.58" holds only in the
  pure-mix attribution; whole-call mHC is flat, not worse (no regression).
- **141 did not touch this family**: its landed folds are attention merge+`o_f`
  (`ds_attn_dec_sgmm`), `gemm_nt_ggml_rope` (`q_b`+rope), and `gemm_nt_ggml_gated` (shared
  gate_up); they only changed the step baseline from 78.2 to 50.4 ms and total step launches from
  1094 to 941 (launch probe 941 here). Its share % denominator is 50.4, not 78.2.

## What changed / skipped / risks

- Added `tools/bench_mhc_step.mm` (only new code; no kernel/config change), this report, task
  Result, `MEMORY.md` line. No plan file edit: `docs/plans/decode-halving.md` is a frozen design
  doc (no slice checklist; 140–142 did not edit it).
- Skipped a full `:8020` A/B step-time rerun: this is a row bench; counts came from a real
  profiled `:8020` step at this tip plus the launch probe; denominator is 141's 50.4 ms.
- The profiled run's `predicted_ms=137.47` is profiled/spec-ON content-dependent (not a quiet
  timing row); only calls/launches/geometry are used. No `:8020` server was left running; daily
  `:8000` from the separate `~/ai/src/radiance-mac-daily` copy untouched.
- Values are generated from deterministic random buffers, not the 112 scratch bench's data;
  same-shape old split rerun reads 0.0514 ms vs 112's 0.0532 ms (4 % env diff) — use the same-run
  ratios for attribution. Bench timing includes a 50×20-dispatch pre-warm per path to avoid the
  cold-clock ~2× first-read artifact.
- The pure-mix 3.72 ms is a subtraction estimate, not a standalone kernel measurement: the
  pcn and mix launches overlap in the old chain (0.0643 < 0.0221+0.0514), so it cannot be summed
  with other rows; whole-call rows are direct.
- Whole-call mHC wall is still **5.87 ms (11.64 %)** and dominated by 77 folds at 5.02 ms; a
  future slice that wants mHC step time must attack the fold body (`ds_pcn_mix_qf`) or move the
  pcn work, not just launch fusion. The fold remains M≤8 decode band (wide rows fall back to the
  3-launch chain inside the launcher), unchanged here.

## Gate / commits

- Gate **`a61b93c29d49a435` PASS** on the slice working tree (host 202/202 after the
  ccache `__FILE__` trap rebuilt `text_test`/`quant_test`/`recipe_test` with `CCACHE_DISABLE=1`
  and `build-host` was placed on scratch because `/home/don/llms/models` had only 1.8 GiB free;
  build-mac 150 s, smoke-mac `radiance-on-mac-ok`); commit as baKon <mike.ski83@gmail.com>, push
  `night/143-decode-mhc-stepbench` (fork), no merge.
- Files: `tools/bench_mhc_step.mm`, `docs/reports/143-decode-mhc-stepbench.md`,
  `tasks/143-decode-mhc-stepbench.md`, `MEMORY.md`.
