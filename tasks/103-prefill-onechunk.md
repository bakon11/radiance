# 103 — Prefill ≥ 1000: one-chunk prompt (kill the 2304 + 16 + 17 split)

**Status:** merged — review **merge** (`2026-12-23T15-31-47-560Z-night-103-prefill-onechunk-1798039863679.json`); `mac/metal` fast-forward to `f9f5cffc`; quiet `s1`: prefill 899.14; doc text `394/45578d2c` → `393/1ac81e4f`; gate `256f1371b73ebd60` PASS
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

## Result

The scheduler split 2337 into 2304 + 16 + 17 through `ChunkGeometry::window_tail`
(linear state + trunk sliding window + prefix cache + checkpoint interval): in
`Scheduler::tail_checkpoint` the window branch `t=(target-max(Q,16))/Q*Q; return t >=
min(I,kWindowSnapshotMin) ? t : -1` applied to `window_tail`, so `plan_chunk` took the
window tail at 2320 and the chat history end (2335) at 2304; `hist_cut` pre-empted the
tail cut → 2304 + 16 + 17 (`probe102.log` -vv: step 0 2304, step 1 16, step 2 17;
debug `a snapshot at 2320, where its chat history ends (2335)`). Config `max-tok 6144`,
`busy-prefill-chunk 3072`, quantum 16, `prefill_span 1` never cut it; `prefill-tail-
snapshot: off` still gave 2320 + 17; `prefix-resume: exact` skips it but changes resume
semantics. Code fix (`144e6f97`, `core/sched/scheduler.cpp` + test): keep the low
`kWindowSnapshotMin` floor for `window_ckpt` only; for `window_tail` take the tail only
where nearest's linear rule takes one (`t > I && t - t/I*I >= max(Q, I/4)`, with the
`(target-max(Q,16))/Q*Q` margin). Below the first interval no tail cut → `plan_chunk(0,
2337, 6144)=2337`; `probe_new.log` -vv shows `step 0: 2337 tok / 1 seq`. Tail share
before: 102 warm profile main MoE 937.3 ms vs tails 98.2 + ~108 ms (≈18 % of
doc-prefill MoE); fresh `prof_before103.log` 976.4 vs 113.7 + ~115 ms (≈19 %); tails'
profile-step totals 236.1 ms vs main 2642.1 ms. Paired quiet warm battery
(`~/m103/warm/pair103.log`, `pair103w.sh`, 220 GiB demote touch, TF
`tensorfold:requests_running` 0 pre/mid/end, sampled max 0, `:8020` killed): base `b1`
held 148.74/336.08 GiB doc prefill **2337/2952.12 ms = 791.63 tok/s**, predicted
128/3402.06 ms; slice `s1` held 149.33/335.49 **2337/2599.13 ms = 899.14 tok/s**
(−352.99 ms, −11.96 %, +13.6 %), predicted 128/3208.01 ms; extra `s1b` (held
148.96/335.86, `qpost=1 max=1` TF busy at end) 2609.26 ms. Five contents unchanged
(m90: 29x37 4/390e9825, haiku 87/b9744b10, 17x23 28/78fde286, hello 26/a771e398, code
480/c2f6cbc4); doc **drifts** with one-chunk batching: base 394/45578d2c → slice
**393/1ac81e4f** (deterministic on s1/s1b; re-baselined). kbench `~/m103f/snap`
(`radiance` sha256 2f19d658..., libr4d MD5 acca2ae5): rows_ggml 22/22, rec78 40/40,
rec91c_attn_m3 56/56, rec91c_attn 144/144, rec74 29/30 + index 10/10, rec93b_prefill
16/16, rec97_nax_i8 4/4. Profile before/after (`prof103.sh`, held 375.23/367.86 — not
the warm 149 window; weights-from-disk inflates absolute prompt_ms 16.64→11.72 s):
before 3 doc chunks main MoE 976.4 + tails ≈229 ms; after one chunk ≈976 ms, dumps 8→5.
Code commit `144e6f97` gate **`90d0206cf6c23104` PASS** (first gate only ccache __FILE__
tests 69 text/84 quant/86 recipe + front rebuilt CCACHE_DISABLE=1, 177/177 pass).
Report `docs/reports/103-prefill-onechunk.md`. Final gate **`256f1371b73ebd60` PASS**
on the report/task/MEMORY commit `6fc3c5cc` — digest cited in this Result/report/MEMORY
by the following citation commit. Stretch ≥850 met (899.14); ≥1000 missed. No merge.
