# 117 — attn decode at long context (priority)

**Status:** ready
**Size:** M–L · **Base:** `mac/metal` @ `b1136437` · **Branch:** `night/117-attn-longctx`
**Mac flag:** host-only until `/home/don/.hermes/cache/scratch/mac_free_113` exists.
**Deadline: report + push by 15:00 CST.**

## What

The daily `:8000` log (2026-12-24 morning) shows decode collapsing with context:

| prompt tok | ttft | decode |
|---|---:|---:|
| 15 | 1.94 s | **73.4 tok/s** |
| 24,303 | 31.5 s | **1.0 tok/s** |
| 27,720 | 7.45 s (cache 24272) | **0.4 tok/s** |
| 275,289 | — | aborted, step warnings for 321 s |

112's wall at ctx 2337: `attn_sparse_sink` 43 calls × 0.131 ms = **5.62 ms/step (7.2 %)** — tiny
there, but attention is linear in ctx (×10 at 24k, ×118 at 275k → hundreds of ms/step), the
likely main scalar of the collapse.

## How

1. **Bench `attn_sparse_sink` at long ctx first** (decode geometry, T=6): 2.3k / 24k / 64k /
   128k / 275k — ms vs ctx (fit the slope). Confirms where the decode wall goes at long ctx.
2. Land the long-ctx decode attention: `docs/plans/decode-halving.md` draft 4 — `csa2_attn_dec`
   (1-sg/head, no smem) + `csa2_sgmm` (4-sg, 8×8, parts + merge) for the decode band; or what
   the bench says. Bit-exact or stated deterministic re-baseline; check KV dtype fp8 path.
3. kbench (rows_ggml, rec91c_attn* if a fixture fits; new fixture for new kernel names);
   paired quiet battery — add a **long-context row** (>=24k) to show the win (short-row doc/code
   too); per-row tok/s + hashes.
4. Report `docs/reports/117-attn-longctx.md` + Result + `MEMORY.md`; gate final commit; push
   fork `night/117-attn-longctx`; **no merge**.

## Acceptance

- ctx→ms bench table (2.3k / 24k / 64k) for `attn_sparse_sink` base; a landed decode-attn kernel
  (or bench-backed "no win") with kbench + battery (incl. long-ctx row); gate PASS; no short-ctx
  / prefill regression; no drift (or stated re-baseline).

## Constraints

- Mac ssh `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`; build
  `scripts/mac/mac-build.sh`; battery `~/mac_battery.py http://127.0.0.1:8020`; snapshots
  `~/m112f`, `~/m109`, `~/m110`.
- The `:8000` daily is Radiance, **no API key** (Bakon) — leave `:8000` alone; `:8020` only,
  killed after each batch; TF parked (no `kill -CONT`); AMD `:8010` untouched.
- Gate env as 103 (`CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1`; ccache `__FILE__` quirk → rebuild
  those objects `CCACHE_DISABLE=1`); codeberg 504 → retry push.

## Result

Bench says `attn_sparse_sink` is **flat in ctx** at decode (T=6, H=64, win=128, topk=512, ratio 1,
lf8): **1.1315 ms/call at ctx 2,337 → 1.1316 at 275,289** (ratio 2 also flat 1.598→1.574 at
2.3k→24.3k; mh8_640 7.996, arithmetic E4M3 1.60, 4-key unroll 1.1313 — all rejected/no change).
The long-ctx wall is the indexer: `index_topk` fell into a one-thread `O(K²·C)` serial path when
the live score width > 32,768 and `index_score` used M threadgroups (6 cores at decode). Landed
two bit-exact Metal kernels: `ds_index_topk` drops the 32,768-bit bitset branch and runs a
256-thread pass-per-rank selection past 4,096 positions, marking chosen scores `-inf` in place
(score plane is per-run scratch, re-scored before its next reader — documented in
`index_runs()` and the op schema) and sorting the chosen positions ascending before the store
so the list matches the base bitset/bitonic path and the op contract's ascending order;
`ds_index_score` splits decode rows (M≤16) over `grid.y` parts (`min(8, 64/M)`) and the decode
wiring is `part <= 0` (graph sends `row_part=0`; the first draft's `part < 0` never fired).
Row bench M=6: `index_topk` 0.930→**0.190** ms @2.3k, 7.962→**4.577** @24.3k (live
24,303≤32,768, base bitset), 9.069→**4.780** @25,678, **17.90/39.45/82.55** ms @64k/128k/275k
(base live>32,768: serial **177,620 ms** measured @24.3k wide live); `index_score` 1.112→
**0.164**, 2.120→**0.366**, 7.293→**0.759** ms @2.3k/24k/64k (diff 0 floats). Equality:
`index_topk` list diff **0/3072** vs base bitset at live widths 5,000/12,000/24,303/25,678 and
0/1024 vs bitonic at 2,337; vs old serial at wide live: **setdiff 0** (same set, order now the
contract's ascending); review2 edge (topk > 2048): the fallback's threadgroup `selpos` (u32[2048])
is used only when `min(K,C) ≤ 2048`, larger `min(K,C)` writes chosen positions to device `sel`
and t0 insertion-sorts ascending — **diff 0/10000** (width 3000, K 5000), **0/8192** (width 8192,
K 4096), **0/4096** (K 2048), **0/4098** (K 2049) vs base bitset. kbench final: main 276 checked/275 passed/1 pre-existing `rec74 mhc_mix
hc=8` exact fail, worst `2.520e-03`, 236 capped, 8 vacuous, 2 pre-existing mhc_mix out-of-bounds
notes; `rec74 --op index` 10/10 `0.000e+00`; `rec93b` 16/16, `rec97` 4/4 `7.390e-03`. Final
paired battery b4/s4 (`:8020` only; `:8000` Radiance daily untouched but serving during the
pair — prompt_tokens_total 6.38M→6.91M — so paired, not quiet; qmon 1/1/1; :8020 killed after
each): short rows mostly faster (haiku 2,064→1,771, code 4,454→3,683, hello 525→338 ms), all
hashes same except `doc` session drift (1ac81e4f→5e20b59d, acc 86→90, pre-existing as in 112);
**long24k** row (25,678 tok, 16 out): prefill **55,308→44,937 ms (−18.8%)**, decode
**1,012→950 ms** (15.8→16.9 tok/s, +7%), same hash `60676ab8` — sits under the 32,768 live
cliff so the base already uses the bitset path; wider live widths show the 22,000× serial gap
in the bench. Earlier b3/s3 pair (pre-wiring fix) is superseded; its decode win was topk alone.
Code gate **`8dc8904350cb3ada` PASS** on `6b7c7593` (after recreating `build-host` post repo
path move; ccache `__FILE__` text/quant/recipe objects rebuilt `CCACHE_DISABLE=1`); final
report/task/MEMORY gate **`7f4625b92bfdb41d` PASS** on `ff2a4783`. Review2: rebased onto
`mac/metal` `e971d31d` (112/113/118 merged); code gate **`9603910390bf7ddd` PASS** on `06e07f87`;
report/task/MEMORY final gate **`c578999efeb56cfc` PASS** on `cb1d6e5a`. Report
`docs/reports/117-attn-longctx.md`; branch `night/117-attn-longctx`; no merge.
