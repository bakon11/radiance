# 99 — Prefill ≥ 1000: Metal 4 tensor attention (NAX) re-landed — doc text re-baselined

**Status:** ready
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
- No merge. Push `fork night/99-prefill-attn-nax`. Result in this file + one `MEMORY.md` line.
