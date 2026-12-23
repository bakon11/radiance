# 103 — Prefill ≥ 1000: one-chunk prompt (kill the 2304 + 16 + 17 split)

**Status:** ready
**Size:** L · **Base:** `night/102-prefill-embed-scatter` @ `631b3fa8` (tree of gate `bfba4c1791fa0206` PASS) · **Branch:** `night/103-prefill-onechunk`

## Where we stand

- 102 landed the embed/scatter sweep: `moe_scatter` 143.1 → 11.7 ms (×10.9 device, ×21.7 bench),
  `embed_lookup_planes` 554.9 → 302.5 ms, NEON planes ×3.71; quiet 757.03 → **785.42 / 792.59**
  (−3.6 / −4.5 %), bit-exact (doc text `394/45578d2c`).
- The doc prompt (2337 tokens) does NOT run as one pass: the scheduler splits it
  **2304 + 16 + 17** (94 report §MoE geometry, RAD_MOE_DBG probe). The two tail chunks pay a full
  384-expert MoE tile on 16/17 tokens (94: 6–7 ms per gate_up tail call vs 3.9 ms nax at T=102;
  ~25 % of MoE profile time before 98); 98 routed them to NAX but the tile count is still
  `ne = 384` for ~96/102 rows. After 102's sweep the moe family is the biggest block left.
- Config on the Mac daily: `max-num-batched-tokens: 6144`, `busy-prefill-chunk: 3072`,
  `prefill-staging: off`, `prefix-resume: nearest` (`~/m101f/snap/mac-daily.yaml`) — so the split
  is not max_tok. `core/sched/geometry.cpp` (`chunk_geometry_resolve`, `prefill_shared_tok`,
  seq-chunk quantum) is the first place to look.

## What

1. Find the rule that cuts 2337 → 2304 + 16 + 17 (geometry/quantum/seq-chunk; quote the
   `why` string / field; a config-only fix is ideal).
2. Measure the tail chunks' share on the quiet doc battery (e.g. 2337 vs a 2304-token prompt
   timing, or the profile split) — so the win is known before the code change.
3. Make the doc prompt run in one chunk if the geometry allows (config first: chunk quantum /
   `max-num-batched-tokens` / `busy-prefill-chunk`; then code if the quantum needs a rule).
   Memory/buffer sizes at AR=2337 (T=14022) must fit the Mac config.
4. Paired quiet battery vs the 102-tip base (`~/m102f/snap`), kbench, profile before/after; doc
   text may drift (re-baseline six contents) or stay exact — say which.

## Acceptance (all met → merge)

- Final gate PASS on the final commit; digest cited in Result.
- kbench as 102: rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144,
  rec93b_prefill 16/16, rec97_nax_i8 4/4, rec74 29/30 (+ index 10/10).
- Quiet battery (TF `requests_running` 0 pre/mid/end, `:8020` killed after, quote `already held` /
  `elastic`): six contents deterministic (hashes recorded); no regression vs paired 102-tip base
  row in the same window (column A `predicted_n/predicted_ms`: slice doc prefill ≥ base).
- Profile before/after committed; every claim tied to a command / JSON.

## Stretch (not acceptance)

- doc prefill ≥ 850; ≥ 1000.

## Constraints & harness

- TF `:8000` live: never stop/restart; `:8020` only, killed right after; quiet =
  `tensorfold:requests_running 0`; warm held ~175 GiB window.
- 102 final snapshot `~/m102f/snap` is the paired base build.
- ccache gate note: `CCACHE_BASEDIR` breaks the 4 `__FILE__` tests in build-host — rebuild those
  objects with `CCACHE_DISABLE=1`.
- Build `scripts/mac/mac-build.sh`; battery `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`.
- No merge. Push `fork night/103-prefill-onechunk`. Result into this file + one `MEMORY.md` line.
