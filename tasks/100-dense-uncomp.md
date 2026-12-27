# 100 — Prefill ≥ 1000: drop dense hi+lo compensation (dense weights half-rounded like MoE; text re-baselined)

**Status:** merged — review **merge** (`2026-12-23T10-35-16-569Z-night-100-dense-uncomp-1798021542263.json`); `mac/metal` fast-forward to `45ed4cc2`; quiet `s3b`: prefill 691.92 / decode 0.03896 / code 0.05232; dense `gemm_nt_ggml` matmul2d uncompensated + row bench + kbench + paired quiet battery (deterministic, no regression) + profile; code gate PASS `3e5617f17c4b892b` on `ba987b03`; final gate PASS `ac80d9e829c04faa` on `20f41352`
**Size:** L · **Base:** `night/99-prefill-attn-nax` @ `cbd82295` (tip gate `2c41dab82006f5ea` PASS — no pre-gate) · **Branch:** `night/100-dense-uncomp`

## Where we stand

- 99 re-landed the Metal 4 NAX `attn_sparse_sink`: `attn_sparse_sink` 697.7 → 423.1 ms (−39.4 %,
  1.65×); paired quiet row `s1`/`s1b`: doc prefill **645.76** vs base `b1` 599.93 (+7.1 %); doc text
  came back to m90's **443 / `940076c3`**; five other contents m90.
- After 99 the biggest families (99 report profile): `moe_gemm_ggml` ~1030, `gemm_nt_ggml` ~894,
  `attn_sparse_sink` 423, rest (token_map/embed/…) the remainder.
- 93's measurement (93 report §dense): the compensated dense matmul2d path costs **893 ms vs 671 ms
  uncompensated** — the second MMA on the weight residual (`hi + lo`, 20 KiB shared) was added only
  to restore byte-identical text with the scalar reference.

## What

1. Drop the dense hi+lo compensation in the Metal 4 matmul2d `gemm_nt_ggml` path (half-round the
   dense weights like the MoE path already does, `kCompMoe=false` precedent). Text drift is accepted
   (98/99 re-baselined twice).
2. Confirm the drift and re-baseline: two quiet batteries, six contents recorded (len/md5);
   deterministic across runs.
3. Bench first (93 dense bench shapes), then build, kbench, paired quiet battery vs the 99-tip base
   in the same window, profile before/after.

## Acceptance (all met → merge)

- Final gate PASS on the final commit; digest cited in Result.
- kbench as 99: rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144,
  rec93b_prefill 16/16, rec97_nax_i8 4/4, rec74 29/30 (+ index 10/10).
- Quiet battery (TF `requests_running` 0 pre/mid/end, `:8020` killed after, quote `already held` /
  `elastic`): six contents deterministic (hashes recorded); no regression vs paired 99-tip base row
  in the same window (column A `predicted_n/predicted_ms`: slice doc prefill ≥ base).
- Profile before/after committed; every claim tied to a command / JSON.

## Stretch (not acceptance)

- doc prefill ≥ 750; ≥ 1000.

## Constraints & harness

- TF `:8000` live: never stop/restart; `:8020` only, killed right after; quiet =
  `tensorfold:requests_running 0`; the warm held-176 window (inactive ~14.6M).
- 99 final snapshot `~/m99f/snap` is the paired base build; `~/m98f/snap` is 98's.
- ccache gate note: `CCACHE_BASEDIR` makes `__FILE__` relative and breaks the 4 `__FILE__` tests
  (text/quant/recipe/front) in build-host — rebuild those objects with `CCACHE_DISABLE=1` (no repo change).
- Build `scripts/mac/mac-build.sh`; battery `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`.
- No merge. Push `fork night/100-dense-uncomp`. Result into this file + one `MEMORY.md` line.

## Result

Dropped the dense hi+lo compensation in `libr4d/r4d_ds41_ggml.metal`: `kCompDense = false`
(comment updated), so the Metal 4 `matmul2d` `gemm_nt_ggml` path stages one half weight tile
(no `sw2` residual store, no second `mm.run(tX, tW2, cT)`), same as `kCompMoe=false`; no host
change, no new kernel name/fixture. Bench first (`~/m100/bench100`, 93 dense shapes, comp
`HEAD` vs uncomp tree, min of 8 rounds×4 reps): compensated → uncompensated `52.05→36.48 ms`
(1.43×) at 6144×25600×6144 q6, `14.13→10.08` (1.40×) at 6144×5120×8192, `1.62→1.18` (1.37×),
`7.21→3.67` (1.96×) q8, `4.16→2.77` (1.50×) q5, `1.79→1.24` (1.44×); doc-shaped M=2337:
`20.00→14.43` (1.39×) N25600 K6144, `5.92→4.13` (1.43×), `2.76→1.73` (1.60×) q8. The
uncomp `36.48 ms` matches 93's `out_perf` `35.56 ms`. kbench on `~/m100f/snap`: rows_ggml
22/22 (`1.824e-06`), rec78 40/40 (`4.418e-05`), rec91c_attn_m3 56/56 (`3.261e-09`), rec91c_attn
144/144 (`1.161e-04`), rec74 29/30 (`2.520e-03`, pre-existing `mhc_mix` hc=8) + index 10/10
exact, rec93b_prefill 16/16 (`7.390e-03`), rec97_nax_i8 4/4 (`7.390e-03`). Paired quiet
battery (warm held-180 window after 2×220 GiB touch + dd 180000 MiB; TF `requests_running` 0
pre/mid/end, sampled max 0, `:8020` killed; `already held 180.63 / elastic 304.19 GiB`):
base `b3` (99-tip) doc prefill `2337/3620.5 ms = 645.48`, doc decode `128/3203.1 = 0.03996`,
code `128/2444.5 = 0.05236`; slice `s3` `2337/3380.8 ms = 691.25`, `s3b` `2337/3377.6 ms =
691.92` (+7.1 %), decode `128/3283.4 = 0.03898` / `128/3285.1 = 0.03896` (draft 205/89 vs
base 200/87 — doc text re-baseline; decode path unchanged), code 0.05235/0.05232; second pair
`b2` 645.74 vs `s2` 691.28 / `s2b` 689.88 (+7.1 %/+6.8 %); earlier `s1`/`s1b` 692.31/691.49.
Six contents deterministic across all slice rows: five stay m90 (`29x37 4/390e9825`, `haiku
87/b9744b10`, `17x23 28/78fde286`, `hello 26/a771e398`, `code 480/c2f6cbc4`), doc **394/
`45578d2c89643b3b4b1839d6aac4690a`** (was 443/`940076c3`). Profile table 0 (before/after both
held 180.63/304.19, `prof97.sh`, qpost=0): `gemm_nt_ggml` **894.3→655.6 ms (−238.7 ms,
−26.7 %)**, `moe_gemm_ggml` 1033.9→1032.0, `attn_sparse_sink` 423.0→423.1, `token_map`
1617.0→1631.3 (event artifact), table 0 total 5062.4→4890.1 ms (−3.4 %), prompt_ms
5569.4→5402.6 ms (−3.0 %). Report `docs/reports/100-dense-uncomp.md`. Code gate
**`3e5617f17c4b892b` PASS** on `ba987b03` (first gate only the 4 `__FILE__` tests
text/quant/recipe/front failed from ccache; those objects rebuilt with `CCACHE_DISABLE=1`,
no repo change, 177/177 pass). Final gate **`ac80d9e829c04faa` PASS** on the report/task/MEMORY
commit `20f41352` — digest cited in this Result/report/MEMORY by the following citation
commit. Stretch 750/1000 missed (measured max 692.33).
