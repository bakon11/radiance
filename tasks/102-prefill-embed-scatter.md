# 102 — Prefill ≥ 1000: embed lookups + moe_scatter fast path

**Status:** ready
**Size:** L · **Base:** `night/101-prefill-indexer` @ `f4812141` (tree of gate `b0ceb7bf1aab9660` PASS) · **Branch:** `night/102-prefill-embed-scatter`

## Where we stand

- 101 landed the indexer fast path: `index_score` 600.11 → 64.18 ms, `index_topk` 620.08 → 17.60 ms,
  `gemm_nt_f32` −20.7 %, `gemm_nt` −20.5 %; quiet 692.51 → **760.41** (+9.8 %), bit-exact (doc text
  `394/45578d2c` unchanged). Stretch 750 met, 1000 open.
- After-101 profile (all dumps, sums): `moe_gemm_ggml` 5745, `gemm_nt_ggml` 3585,
  `attn_sparse_sink` 2194, **`embed_lookup_ggml` 877**, `gemm_nt` 729, **`moe_scatter` 698**,
  **`embed_lookup_planes` 692**, `gemm_nt_f32` 505, `mhc_mix` 355 (token_map 8156 event-pair
  artifact; total 23392.61, prompt_ms 4972.43). The three bold ops + mhc are ~15 % of non-artifact.
- `embed_lookup_ggml` (`libr4d/r4d_ds41_ggml_metal.mm:564`) launches grid (E/8, M) over the GGUF
  row table; `embed_lookup_planes` (`ds_embed_lookup_planes`) and `ds_moe_scatter`
  (`libr4d/r4d_ds41_moe_metal.mm:152`) are next to it — inspect what they do at M=2337.

## What

1. Profile first: shapes/call counts at AR=2304 for `embed_lookup_ggml` (29 calls, 877 ms),
   `embed_lookup_planes` (40 calls, 692 ms), `moe_scatter` (800 calls, 698 ms), `mhc_mix` (355 ms).
   State what each is doing (row decode, routing scatter, …) and why it costs what it costs.
2. Speed the winners at the doc shapes: vectorised row decode / better thread layout / fewer
   redundant reads — same pattern as 99/101. Bench first, then build, kbench, paired quiet battery
   vs the 101-tip base (`~/m101f/snap`) in the same window, profile before/after.
3. Bit-exactness preferred (101 kept doc text identical); if a change drifts text, record the new
   six contents (len/md5) and say so.

## Acceptance (all met → merge)

- Final gate PASS on the final commit; digest cited in Result.
- kbench as 101: rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144,
  rec93b_prefill 16/16, rec97_nax_i8 4/4, rec74 29/30 (+ index 10/10).
- Quiet battery (TF `requests_running` 0 pre/mid/end, `:8020` killed after, quote `already held` /
  `elastic`): six contents deterministic (hashes recorded); no regression vs paired 101-tip base
  row in the same window (column A `predicted_n/predicted_ms`: slice doc prefill ≥ base).
- Profile before/after committed; every claim tied to a command / JSON.

## Stretch (not acceptance)

- doc prefill ≥ 800; ≥ 1000.

## Constraints & harness

- TF `:8000` live: never stop/restart; `:8020` only, killed right after; quiet =
  `tensorfold:requests_running 0`; warm held ~180 GiB window.
- 101 final snapshot `~/m101f/snap` is the paired base build.
- ccache gate note: `CCACHE_BASEDIR` makes `__FILE__` relative and breaks the 4 `__FILE__` tests
  (text/quant/recipe/front) in build-host — rebuild those objects with `CCACHE_DISABLE=1`.
- Build `scripts/mac/mac-build.sh`; battery `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`.
- No merge. Push `fork night/102-prefill-embed-scatter`. Result into this file + one `MEMORY.md` line.
