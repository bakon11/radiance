# 101 — Prefill ≥ 1000: indexer fast path (index_score / index_topk / index_candidates / gemm_nt_f32)

**Status:** ready
**Size:** L · **Base:** `night/100-dense-uncomp` @ `45ed4cc2` (tree of gate `ac80d9e829c04faa` PASS; also on `mac/metal` after 100) · **Branch:** `night/101-prefill-indexer`

## Where we stand

- 100 landed dense uncompensated (`kCompDense=false`): `gemm_nt_ggml` 894.3 → 655.6 ms
  (−26.7 %); paired quiet battery 645.48 → **691.92** (+7.1 %); doc text re-baselined
  394 / `45578d2c89643b3b4b1839d6aac4690a` (five other contents stay m90).
- After-100 profile (`prof_after100.log`, all dumps, sums): `token_map` 8156 (event-pair
  artifact), `moe_gemm_ggml` 5745, `gemm_nt_ggml` 3585, `attn_sparse_sink` 2194, `gemm_nt` 922,
  `embed_lookup_ggml` 877, `moe_scatter` 698, `embed_lookup_planes` 692, **`gemm_nt_f32` 637,
  `index_topk` 620, `index_score` 600, `index_candidates` 21**, `mhc_mix` 355.
- `ds_index_score` in `libr4d/r4d_ds41_attn.metal:187` is commented "decode band"
  (128-wide keys, one thread a row?) and `ds_index_topk` (:353) is "one thread a row" — the same
  "decode kernel used for prefill chunks" situation that gave 99 its 2.4×.

## What

1. Profile first: which shapes dominate `index_score` / `index_topk` / `gemm_nt_f32` at
   AR=2304 (the doc main chunk) and what the kernels do now (read `r4d_ds41_attn_metal.mm`
   `index_score_m`, `ds_index_score`, `ds_index_topk`, and where `gemm_nt_f32` comes from —
   probably the indexer wq_b / weights_proj f32 projections).
2. Speed the indexer stack for prefill: `index_score` via matmul2d/NAX-style rows (or vectorised
   rows), `index_topk` parallel per row (GPU top-512), `index_candidates` if cheap; `gemm_nt_f32`
   → bf16 matmul2d if it is indexer/linear projections (or leave, state why).
3. Bench first at the doc shapes (harness like `m93/test_attn_nax` / `m94/naks.metal`), then
   build, kbench, paired quiet battery vs the 100-tip base (`~/m100f/snap`) in the same window,
   profile before/after.

## Acceptance (all met → merge)

- Final gate PASS on the final commit; digest cited in Result.
- kbench as 100: rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144,
  rec93b_prefill 16/16, rec97_nax_i8 4/4, rec74 29/30 (+ index 10/10).
- Quiet battery (TF `requests_running` 0 pre/mid/end, `:8020` killed after, quote `already held` /
  `elastic`): six contents deterministic (hashes recorded); no regression vs paired 100-tip base
  row in the same window (column A `predicted_n/predicted_ms`: slice doc prefill ≥ base).
- Profile before/after committed; every claim tied to a command / JSON.

## Stretch (not acceptance)

- doc prefill ≥ 750; ≥ 1000.

## Constraints & harness

- TF `:8000` live: never stop/restart; `:8020` only, killed right after; quiet =
  `tensorfold:requests_running 0`; warm held-180 window.
- 100 final snapshot `~/m100f/snap` is the paired base build.
- ccache gate note: `CCACHE_BASEDIR` makes `__FILE__` relative and breaks the 4 `__FILE__` tests
  (text/quant/recipe/front) in build-host — rebuild those objects with `CCACHE_DISABLE=1` (no repo change).
- Build `scripts/mac/mac-build.sh`; battery `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`.
- No merge. Push `fork night/101-prefill-indexer`. Result into this file + one `MEMORY.md` line.
