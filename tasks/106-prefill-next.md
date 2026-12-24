# 106 — prefill next: post-103 profile → next lever

**Status:** ready
**Size:** L · **Base:** `mac/metal` @ `8a90f573` · **Branch:** `night/106-prefill-next`
**Mac flag:** wait for `/home/don/.hermes/cache/scratch/mac_free_104` before any ssh / build / `:8020`.

## What

Line is at **899.14 tok/s** (103: one-chunk, doc 2337 → single chunk) vs TF 981; stretch 1000.
The 94-era profile (pre-98) is stale: MoE, attention, dense, indexer, embed/scatter have all
moved since. Get a fresh profile of the current tree and land the next biggest lever.

## Phase 0 — host-only, while another slice holds the Mac

No ssh, no build, no serve. Read: `docs/reports/94-prefill-nax-profile.md`,
`docs/plans/prefill-1k.md`, `.worktrees/night/103-prefill-onechunk/docs/reports/{99,100,101,102,103}*.md`,
`docs/reports/tf-metal-kernel-notes.md`; the prefill code in `libr4d/` + `core/sched/scheduler.cpp`.
Draft your hypothesis section (what the profile should show now, what you expect the top block
to be, candidate levers from the 1k plan still unlanded: omlx #5031 bounded buffer pool, sorted
NAX MoE tiles BM=32/BN=64, NAX attention variants, …). Poll for the flag with `sleep 30` between
checks (cheap; no ssh until it exists).

## Phase 1 — when `mac_free_104` exists

1. `git fetch`; rebase onto `mac/metal` if it moved (it may carry 104's fix); build on the Mac
   (`scripts/mac/mac-build.sh`).
2. **Profile the current tree** (the 103/104 `prof103.sh` style: doc prompt 2337, `max_tokens 4`,
   spec ON, `:8020` only; TF `:8000` may be stopped for a row — traffic reroutes; restore after):
   per-op table, cumulative ms, share. Note it runs at whatever held window you get; say so.
3. Pick the **single biggest remaining block** whose lever the evidence supports; implement it
   (general code, any model; keep it small); kbench; gate.
4. **Paired quiet battery** vs the `mac/metal` base at that moment, same memory window both rows
   (TF stopped for both or warm ~149 GiB; `qpre=qmid=qpost=maxq=0`; `:8020` killed after).
5. Report `docs/reports/106-prefill-next.md` + Result + one `MEMORY.md` line; gate final commit;
   push fork `night/106-prefill-next`. No merge.

## Acceptance (floors)

- Profile table of the current tree committed (what the time is now: block, ms, share).
- One lever landed with kbench + gate PASS (digest cited) and a paired quiet battery showing the
  gain (or, if the lever was parity-only, say so and leave the next candidate in the report).
- Report + Result + MEMORY line; kbench floors as 103; no text-drift worse than today.
- **Stretch:** prefill ≥ 1000.

## Constraints

- TF `:8000` live (may be stopped for a row, restore after); `:8020` only, killed right after
  each batch; AMD `:8010` untouched; no merge; ccache gate env as 103 (`CCACHE_BASEDIR=$PWD
  CCACHE_NOHASHDIR=1`; 4 `__FILE__` objects rebuilt with `CCACHE_DISABLE=1`).
