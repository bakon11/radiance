# 116 — moe-decode-slots: TF-style MoE decode GEMV (slots, no matmul2d)

**Status:** ready
**Size:** M · **Base:** `mac/metal` @ `b1136437` · **Branch:** `night/116-moe-decode-slots`
**Mac flag:** host-only until `/home/don/.hermes/cache/scratch/mac_free_113` exists.
**Deadline: report + push by 15:00 CST.**

## What

Draft 1 of `docs/plans/decode-halving.md` (§5): the biggest decode change, **−6 exact /
−12 re-baseline** on `moe_gemm_ggml` (19.9 ms/step, 80 calls, 27 % of the step). The lesson
from 109: TF puts **no MMA** in decode MoE — it's a non-staging FMA matvec over expert slots.

Structure to implement (TF's, Apache-2.0 — credit in the report):
- `slots[] = (expert, start, cnt)` grid over expert *slots* (×2 gate/up);
- **16 output rows per 32-lane simdgroup** (2 lanes/row), **KS=8/6 in-threadgroup split-K**
  (256 / 192 threads);
- `m1` / `m2` / `m23` / `multi` cnt templates (1–4 tokens per weight decode),
  `half4` FMA / `float4` acc, **fp16 group sums + one f32 scale per 128-col block**;
- bit-exact variant first (serial per-unit add kept) — the −6; re-baseline variant −12.

## How

1. **Row bench first** (`~/m109` harness): the real T=36/ne=384 counts (1.7 rows/expert), iq2/iq3
   gate_up + down; base vs slots ms + bitdiff. Drop it if it doesn't win.
2. Integrate: gate swap in `gg_moe_m` (decode band only, T ≤ 36 / dense-routing), new MSL in
   `libr4d/r4d_ds41_ggml_dec.metal` or a `gg_dec_moe_*` successor.
3. kbench as 110 (rows_ggml 22/22, rec78, rec91c_attn*), fixture for any new kernel name;
   paired quiet battery (same window; TF parked — the daily `:8000` is Radiance now, leave it;
   `:8020` killed after; `qpre=qmid=qpost=maxq=0`); per-row tok/s + hashes.
4. Report `docs/reports/116-moe-decode-slots.md` + Result + `MEMORY.md`; gate final commit;
   push fork `night/116-moe-decode-slots`; **no merge**.

## Acceptance

- Row bench table (base vs slots: ms, bitdiff, at T=36/ne=384 real counts) and either a landed
  exact variant (bitdiff 0) or a stated deterministic re-baseline (hashes re-pinned);
- kbench; paired quiet battery (doc baseline 39.5 tok/s class, code 51.8 class); gate PASS;
  no prefill regression.
- If the exact variant is too slow, land the faster re-baseline variant and say so.

## Constraints

- Mac `:8020` only, killed right after each batch; the `:8000` daily is Radiance (no API key,
  leave alone); AMD `:8010` untouched; TF parked (no `kill -CONT`).
- Gate env as 103 (`CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1`; ccache `__FILE__` quirk → rebuild
  those objects `CCACHE_DISABLE=1`); codeberg 504 → retry push.
