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

## Result

**Done (no merge; fork `night/106-prefill-next`, base `mac/metal` @ `718574b8` = 8a90f573 +
104 docs).** Fresh profile (held 142.15 GiB, TF frozen) kept `moe_gemm_ggml` first:
**970.6 ms / 29.6 %** (then `embed_lookup_planes` 760.4 ms host page faults, `gemm_nt_ggml`
615.4, `attn_sparse_sink` 423.4, `gemm_nt` 140.2, `gemm_nt_f32` 100.5, `embed_lookup_ggml`
93.4, `mhc_mix` 66.2; total 3284.4 ms) — report table committed. A temporary `RAD_MOE_HIST`
probe (removed) showed the routing is skewed: per layer 249–320/384 experts get ≤32 rows
(21–113 get 0), 34–67 get >64 (max 473–1852). Lever landed in
`libr4d/r4d_ds41_ggml_i8.metal`: `gg_nax_moe_i8` templated on `<T,BM>` and the iq2/iq3
kernels pick **BM=16/32/64 per expert** from `off[e+1]-off[e]` (same probed n/m layout
formula for all three; M=16 skips `wv1`). Bench first (`~/m106/bench6.log`): real-count doc
shapes **gate_up iq2 14.20→12.14 ms 1.169×, iq3 15.34→13.34 1.150×, down 7.30→6.36 1.148×,
bitdiff 0**; edge shapes bitdiff 0. kbench as 103: rows_ggml 22/22 1.824e-6, rec78 40/40
4.418e-5, rec91c_attn_m3 56/56 3.261e-9, rec91c_attn 144/144 1.161e-4, rec74 29/30 2.520e-3
+ index 10/10, rec93b 16/16 7.390e-3, rec97 4/4 7.390e-3. Paired quiet battery (TF frozen
`SIGSTOP`, held 141.54 vs 141.55; pair 2 141.99 vs 141.56; qpre=qmid=qpost=maxq=0, `:8020`
killed, TF restored): base `b1` **901.79 tok/s** (2337/2591.51 ms) → slice `s1`
**943.17** (2477.82 ms, −4.39 %); `b2` 904.75 → `s2` **943.58** (−4.12 %); decode/code
unchanged; six contents byte-identical base/slice, doc **393/`1ac81e4f`** (no new drift).
Post profile MoE **970.6→859.1 ms (−11.5 %)**, others unchanged. Code commit `4963b02d`
gate **`c5f14c750bb65f53` PASS** (4 `__FILE__` ccache objects rebuilt `CCACHE_DISABLE=1`);
report/task/MEMORY commit `0b5bd915` final gate **`03c3e1bfe8582394` PASS** (33.6 s), cited here by the following citation commit. Stretch
≥1000 missed (943.58). Next candidate: `gemm_nt`+`gemm_nt_f32` 240.7 ms still warp-FMA
(`dspark.fc` 78.7 ms, router 83.9 ms, indexer q_b 48.5 ms) — a bf16/f32 `matmul2d` dense
path; omlx #5031 does not map (arena/batch allocated once).
