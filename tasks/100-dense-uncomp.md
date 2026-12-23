# 100 — Prefill ≥ 1000: drop dense hi+lo compensation (dense weights half-rounded like MoE; text re-baselined)

**Status:** ready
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
