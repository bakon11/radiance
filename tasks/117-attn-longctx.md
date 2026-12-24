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
