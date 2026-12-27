# 99 — Prefill ≥ 1000: Metal 4 tensor attention (NAX) re-landed — doc text re-baselined

**Status:** merged — review **merge** (`2026-12-23T09-48-16-659Z-night-99-prefill-attn-nax-1798018993373.json`); `mac/metal` fast-forward to `cbd82295` (carries 97 + 98 + 99); tip gate `2c41dab82006f5ea` PASS (on `a5c54387`); quiet `s1b`: prefill 645.76 / decode 0.03993 / code 0.05236. NAX re-landed + row bench + kbench + paired quiet battery (deterministic, no regression) + profile; (code `6cd7f866` gate `b3af5ec194823fd3`)
**Size:** L · **Base:** `night/98-prefill-moe-1k` @ `d6efc0e2` (tip gate `715bc83ea086f010` PASS — no pre-gate) · **Branch:** `night/99-prefill-attn-nax`

## Where we stand

- 98 landed the lowered MoE gates (i8 at `T >= 16*ne`, half NAX at `T >= 16*top_k`) — **parity** in the
  end: bit-bench main T=14022 half 13.42 vs i8 13.87 ms, tail T=96 half 3.23 vs scalar 1.04 (NAX tail
  3.1× slower than 95's scalar kernel). Quiet row `t1` (held-176 pair): doc prefill **594.06**,
  decode 0.04010, code 0.05235 vs base `b4` 588.74 / 0.03899 / 0.05236. Doc text re-baselined:
  **393 / `1ac81e4f`** (was 443 / `940076c3`); the other five contents stay m90.
- After-98 quiet profile (`prof_after98`): table 0 = 3636.0 ms — `moe_gemm_ggml` 1036.0,
  `gemm_nt_ggml` 893.8, `attn_sparse_sink` 697.3, other ~1009.
- 93 already tried Metal 4 tensor attention: **2.4× faster in the row bench** (`m93/test_attn_nax`,
  descriptor 16/32, bf16, online softmax), cut `attn_sparse_sink` to 427 ms, but its reduction order
  changed the doc-2337 text → its kernels/pipeline were removed in 93b (no dead code in tree).
  Text drift is accepted since 98.

## What

1. Re-land the Metal 4 tensor/NAX `attn_sparse_sink` path from the 93 work (look in git history /
   the `night/93-prefill-compute-2` line for `test_attn_nax` and the NAX attention kernels; the
   current tree has the scalar `mh8` kernel only).
2. Bench first: row bench (`m93/test_attn_nax` shapes) to confirm the 2.4×; then build, kbench
   (attention fixtures), quiet battery paired against the 98-tip base in the same window, profile
   before/after.
3. Text: doc will change again → re-baseline (two quiet batteries, six contents recorded; the
   five non-doc contents should stay m90).

## Acceptance (all met → merge)

- Final gate PASS on the final commit; digest cited in Result.
- kbench as 98: rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144,
  rec93b_prefill 16/16, rec97_nax_i8 4/4, rec74 29/30; NAX attention rows may add fixtures.
- Quiet battery (TF `requests_running` 0 pre/mid/end, `:8020` killed after, quote `already held`
  / `elastic`): six contents deterministic (hashes recorded); no regression vs paired 98-tip base
  row in the same window (column A `predicted_n/predicted_ms`: slice doc prefill ≥ base).
- Profile before/after committed; every claim tied to a command / JSON.

## Stretch (not acceptance)

- doc prefill ≥ 700; ≥ 1000.

## Constraints & harness

- TF `:8000` live: never stop/restart; `:8020` only, killed after; quiet = `tensorfold:requests_running 0`.
- ccache gate note from 98: `CCACHE_BASEDIR` makes `__FILE__` relative and broke recipe/quant/text
  tests in build-host — rebuild those objects with `CCACHE_DISABLE=1` (no repo change).
- Battery `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`; quiet row needs the warm
  page-cache state (inactive ~14.6M; the held-176 pair is the good window).
- Build `scripts/mac/mac-build.sh`; snapshots `~/m98f/snap` are the 98 final build (base for paired rows).
## Result

Re-landed the 93 Metal 4 tensor attention (NAX) `attn_sparse_sink` path: `libr4d/r4d_ds41_attn.metal`
gets the 272-line `ds_nax` block back after `ds_attn_sparse_sink_mh8_640`; `r4d_ds41_attn_metal.mm`
loads optional `g_pipe_nax_lf8`/`_bf` (MSL 4 only) and dispatches `M >= 64 && H % 16 == 0 &&
nk <= 768` before mh8 with `lf8 ? lf8 : bf`, grid `(H/16, M)` × 128 threads; misses fall back to
mh8. Row bench first (`~/m93/test_attn_nax`, 93 doc shape M=2337 ratio2 H=64 win128 topk512):
mh4 26.30 ms vs nax 10.56 ms **2.49×** (M=64 2.53×, M=256 2.04×), confirming 93's ~2.4× against
mh4; merged-source bench against current mh8 at M=2337: ratio2 13.98→10.56 **1.32×**, ratio1
17.97→12.02 **1.49×** (mh8/nax bitdiff 0.007 % / 0.019 %). kbench on `~/m99f/snap`:
rows_ggml 22/22 (`1.824e-06`), rec78 40/40 (`4.418e-05`), rec91c_attn_m3 56/56 (`3.261e-09`),
rec91c_attn 144/144 (`1.161e-04`, was `4.507e-05`; NAX rows now exercised), rec74 29/30
(pre-existing mhc_mix hc=8, `2.626e-03`) + index 10/10 exact, rec93b_prefill 16/16
(`7.390e-03`; attention cases 6/7 take `nax_bf`/`nax_lf8`), rec97_nax_i8 4/4 (`7.390e-03`).
Paired quiet battery (warm held-176 window, TF `requests_running` 0 pre/mid/end, sampled max 0,
`:8020` killed): base `b1` (09:25:58→09:26:10Z, held 178.58 / elastic 306.24 GiB) doc prefill
`2337/3895.5 ms = 599.93`, decode `128/3193.6 = 0.04008`, code `128/2443.5 = 0.05239`; slice
`s1` (09:26:31→09:26:44Z, 178.69 / 306.13) **`644.77`** / `0.03994` / `0.05234`; slice `s1b`
(09:27:05→09:27:19Z, 178.78 / 306.03) **`645.76`** / `0.03993` / `0.05236`. No regression:
slice doc prefill ≥ paired base (+7.0 %, +7.1 %); decode/code within 0.4 % noise. Six contents
deterministic across s1/s1b: 29x37 4/`390e9825`, haiku 87/`b9744b10`, 17x23 28/`78fde286`, hello
26/`a771e398`, code 480/`c2f6cbc4` (all m90), doc **443/`940076c3`** (was 393/`1ac81e4f`; equals
m90's pre-98 doc). Profile before/after (`prof_before99`/`prof_after99`, qpost=0; before held
178.79/306.03, after 319.11/165.70 conservative): `attn_sparse_sink` **697.7→423.1 ms (−39.4 %,
1.65×)**, table 0 total 5409.2→5139.3 (−5.0 %), prompt_ms 5924.9→5648.7 (−4.7 %); other families
unchanged (moe 1030.0→1037.3, gemm_nt 893.2→894.3, token_map 1682.9→1678.3 event-pair artifact).
Report `docs/reports/99-prefill-attn-nax.md`. Code gate **`b3af5ec194823fd3` PASS** on `6cd7f866`
(build-host 177/177; 4 `__FILE__` test objects rebuilt with `CCACHE_DISABLE=1`, no repo change).
Final gate **`2c41dab82006f5ea` PASS** on commit `a5c54387` (code commit `6cd7f866` gate `b3af5ec194823fd3`). Stretch (doc ≥700 / ≥1000) missed —
measured **645.76** (max).
