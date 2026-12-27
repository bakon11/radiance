# 121 — decode attention on simdgroup MMA (`csa2_attn_dec` + `csa2_sgmm`)

**Slice:** 121 · **Branch:** `night/121-attn-decode-sgmm` · **Base:** `mac/metal` @ `cafdb79e` · **Date:** 2026-12-24

TF's `csa2_sgmm` decode attention shape over DS41's block-table caches, in the decode band
(`M < 64`) of `attn_sparse_sink` (`libr4d/r4d_ds41_attn.metal` + `libr4d/r4d_ds41_attn_metal.mm`):

- **`ds_attn_dec_sgmm`** — four simdgroups (128 threads) a (row, 8 heads): 8x8 bf16 `simdgroup_matrix`
  QK^T and f32 PV over the window + selected keys, key gather through the block table (window q16 rows,
  compressed lf8 `e4m3_e4m3_16` or bf16), split-K parts `(m, l, 512)` in the op's scratch, and a
  `ds_attn_dec_sgmm_merge` kernel (one 32-thread threadgroup a (row, head, 128 dims)). Ratio 0 rows
  run the same kernel over the window.
- **TF's `csa2_attn_dec`** (one simdgroup a head, window only, no threadgroup memory or barrier) was
  implemented and benched, then **dropped** (record + drop, see the ratio 0 table): 3.1-3.8x slower
  than the `ds_attn_dec_sgmm` kernel + merge total at M <= 32. It is no longer in `r4d_ds41_attn.metal`.

Host selection: `M < 64`, `H % 8 == 0`, D 512, `(!lf8 || (cslot & 15) == 0)`; prefill (`M >= 64`) keeps
nax / mh8 / mh4 untouched. Split policy `attn_dec_splits`: 4 splits while `M*(H/8) < 192`, else 2;
scratch `attn_dec_parts_max(M, H)` (126 rows x H x 514 x f32 at H=64 = 15.8 MiB, sized at declare from
the band's M upper bound), the launcher falls back to one split (direct output, no parts) when the
caller's scratch is short. `AttnA`/`DsAttnA` gain a trailing `int32_t splits` (ABI append).

## Row bench (Apple M5 Ultra, 80 cores, Metal 4)

`~/m121/bench121` on the tree's metal verbatim, H=64 D=512 win=128 topk=512 ctx=2337, ratio 1 lf8 /
ratio 2 lf8; medians of 20-dispatch loops; `sgmm` rows include the merge (merge alone 0.010-0.020 ms);
base = `ds_attn_sparse_sink_768` (M=1) or `ds_attn_sparse_sink_mh4_768`. The ratio 0 rows below come
from `~/m121/b1` on the final kernel instead (bench121 only times ratio 0 at splits=1): there the
kernel, the merge and the **paired kernel+merge dispatch** (what the host launches) are each timed, and
the gain is base / paired total.

| M | base ms | sgmm s1 | sgmm s2 | sgmm s4 | selected (policy) | gain |
|---:|---:|---:|---:|---:|---|---:|
| ratio 1 lf8 | | | | | | |
| 1 | 0.1580 | 0.3483 | 0.1737 | **0.0928** | s4 0.0928 | 1.70x |
| 6 | 0.1824 | 0.2841 | 0.1617 | **0.0910** | s4 0.0910 | 2.00x |
| 16 | 0.3369 | 0.2773 | 0.1688 | **0.1292** | s4 0.1292 | 2.61x |
| 32 | 0.5435 | 0.2844 | **0.2616** | 0.2371 | s2 0.2616 | 2.08x |
| 40 | 0.6389 | 0.2906 | **0.2909** | 0.2934 | s2 0.2909 | 2.20x |
| ratio 2 lf8 | | | | | | |
| 1 | 0.1451 | 0.3892 | 0.2002 | **0.1069** | s4 0.1069 | 1.36x |
| 6 | 0.1815 | 0.3248 | 0.1884 | **0.1053** | s4 0.1053 | 1.72x |
| 16 | 0.3263 | 0.3204 | 0.1939 | **0.1428** | s4 0.1428 | 2.28x |
| 32 | 0.5309 | 0.3254 | **0.2993** | 0.2622 | s2 0.2993 | 1.77x |

Selected gain is the split `attn_dec_splits` picks (`M*(H/8) < 192` -> 4, else 2: M=1/6/16 s4,
M=32 g=256 s2, M=40 g=320 s2), so the M=32 rows quote s2 (2.08x ratio 1, 1.77x ratio 2), not the
faster-but-unselected s4 next to it.

Window only (ratio 0, `b1` harness on the final kernel at the same geometry unless noted; `swa` =
TF's csa2_attn_dec, benched before it was dropped; sgmm total = the **paired kernel+merge dispatch**):

| M | old-path base | swa (dropped) | sgmm kern | merge alone | sgmm total | policy | gain |
|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | 0.0375 (single) | 0.1208 | 0.0259 | 0.0133 | **0.0316** (repeat 0.0327) | s4 | **1.19x** |
| 6 | 0.0468 (mh4) | 0.0990 | 0.0256 | 0.0135 | **0.0320** | s4 | 1.46x |
| 32 | 0.0981 (mh4) | 0.1731 | 0.0448 | 0.0154 | **0.0529** | s2 | 1.85x |

- **M=1 baseline is the single kernel**, not mh4: the host's old path at M=1 is
  `ds_attn_sparse_sink_768` (`mh` is only chosen from M >= 2). `bench121_final.log` times that
  window-only row at 0.0375 ms, so the true M=1 gain is **1.19x** (0.0375 -> 0.0316). `b1` calls
  `ds_attn_sparse_sink_mh4_768` for every M and at M=1 read 0.040-0.085 ms across runs — that
  column is not the host path at M=1, so the earlier 2.70x was wrong. At M=6/32 the old path is mh4
  and the table's own same-run mh4 numbers apply.
- `kern` and `merge alone` are 20-repeat medians of a **single** dispatch each. `sgmm total` is a
  separate measurement: the kernel then the merge dispatched back-to-back per repeat in one encoder
  (the host's launch order), so it is not `kern + merge alone` (0.0316 vs 0.0259 + 0.0133 = 0.0392):
  the back-to-back pair overlaps across the two dispatches and each single-kernel column pays its
  own inter-dispatch gap. The gain column uses the paired total, as the host launches the pair.
- `swa` was timed without a merge (it is a single self-contained kernel), so its margin is against
  the sgmm total: 3.8x / 3.1x / 3.3x at M = 1 / 6 / 32.

Accuracy vs the mh4 baseline on the same buffers: `rel_l2` 1.1e-05 .. 6.2e-05, 8-609 bf16
rounding diffs per call, 0 NaN/nonfinite mismatches (same online-softmax order, not bit-exact).
The pre-race-fix run of the same harness (M=1..19) is what picked the policy: s4 wins through
g <= 152, s2 at g = 256; M=40 shows s1/s2/s4 within noise (0.29 ms), so the 192-group cut is fine.

## Findings (what the numbers cost)

1. **M5U runs one threadgroup a core, and TF's shape is latency-bound.** With 48 TGs (M=6, H=64) only
   48 of 80 cores are busy and a single TG sweeps all 80 8-key blocks serially; at M=1 (8 TGs) the
   kernel takes the same ~0.47 ms as at M=6. Split-K is not optional: s4 cuts M=1 from 0.348 to
   0.093 ms and M=6 from 0.284 to 0.091 ms (the parts+merge round trip is 0.010-0.014 ms).
2. **`simdgroup_matrix` arrays in a C array stay in thread-local memory.** `qm[16]` and `acc[16]`
   compiled to two `alloca [16 x simdgroup_matrix]` with only 2 matrix calls in the IR; at M=6
   splits=1 the kernel was 0.497 ms, 3.4x slower than the same body with 16 named variables
   (`qm0..qm15`, `acc0..acc15`, 0.284 ms at s1; the s4 win is on top of that). Flattened all
   16-way loops in the body (the `#pragma unroll` did not promote them).
3. **TF's `csa2_attn_dec` (swa) loses at every M <= 32** (0.099-0.173 ms vs the 0.032-0.053 ms sgmm
   kernel+merge total, 3.1-3.8x): one warp a head cannot hide the 128-key serial FMA/exp loop while
   the 4-sg matrix shape spreads the sweep over 4 cores. It was dropped (not in the metal; numbers
   above), and the host selects `ds_attn_dec_sgmm` for window-only rows too (ratio 0 rows get the
   same split-K + merge: 1.19-1.85x over the old path on the rows measured — 1.19x at M=1 where the
   old path is the single kernel, 1.46x/1.85x at M=6/32 where it is mh4).
4. **Two correctness bugs caught by the kbench fixture and the row bench** (both fixed, see commits):
   - lf8 key decode indexed the e4m3 table with the *byte offset* (`e4[off + 512 + (dim >> 4)]`) instead
     of the table's byte value (`e4[cc8[off + 512 + (dim >> 4)]]`) — every compressed key decoded from
     out-of-bounds threadgroup memory, which is why the first row-bench run was all-NaN.
   - a shared `sh.any` "no valid key in this 8-key block" skip flag raced: a warp could read the flag
     after the barrier while simdgroup 0 was already overwriting it for the next block, so `continue`
     skipped a block with valid keys (M=16..40 attractor cases at 2-9e-2 rel_l2, different splits per
     run). Every block now runs and absent keys are masked in the softmax.

## kbench (re-run on the Mac build of `9658a9b8`, gate `50264c554fd23bac`; its code is the tree of
`820c2f74`, the review-3 commit changes report/task/MEMORY text only)

- **`rec121_attn_dec.rkb`** (new 4-case decode-band fixture, `data/kbench_rows/`): **8 checked, 8
  passed, 0 failed, 0 skipped; worst rel_l2 = 5.306e-05** on the final-code build (5.311e-05 on the
  pre-rebase build) (4 cases x libr4d + libref, `ds41_attn_sparse_sink_d512_bf16`
  and `ref_attn_sparse_sink` reached, 4 cases in guarded allocations, 0 overruns). Cases: ratio 0
  M=6 (window-only sgmm, 4 splits), lf8 ratio 2 M=6, lf8 ratio 2 M=1, bf16 ratio 2 M=6 (all with
  window 16, topk 16). Libref answers were re-recorded on the Mac build (a host-recorded rerecord
  failed libref's own-answer exact check at rel 2.062e-06 on case 1).
- Main five fixtures (`rows_ggml`, `rec78`, `rec91c_attn_m3`, `rec91c_attn`, `rec74`), **re-run after
  the rebase and the swa deletion on the Mac build of `9658a9b8`** (the earlier pre-rebase run, build
  of `f3a28881`, gave the same counts with worst 2.740e-03): **276 checked, 275 passed, 1 failed** —
  the pre-existing `rec74` `mhc_mix hc=8` libref own-answer exact mismatch (rel 1.055e-08, tol 0;
  same as 99/102/112/113/117), 236 capped, 8 vacuous, worst rel_l2 2.626e-03. This run replays
  `rec91c_attn`'s `M <= 40` window-133 cases through the decode path too.
- Same final-code build: `rec74 --op index`: **10/10** (0.000e+00). `rec93b_prefill`: **16/16**
  (7.390e-03). `rec97_nax_i8`: **4/4** (7.390e-03). `rec113_dec256`: **8/8** (1.652e-05).
  `rec116_slots`: **8/8** (7.785e-05).

## Paired battery (:8020, base = `~/m120/snap_base` cafdb79e snapshot)

Three pairs `b1/s1 b2/s2 b3/s3` via `~/m121/pair121.sh` calling `~/m106/bat106.sh` on `:8020` only
(server killed after every row; `:8000` Radiance daily left up). Base = `~/m120/snap_base/radiance`
(cafdb79e, with its own `radiance_home`), slice = `~/m121/snap/radiance` (the gate build of `f3a28881`).
The bat106 q-fields read the tensorfold metric, absent on `:8000` now (logged `0 0 0 0`); the daily's
own `vllm:num_requests_running` was 1 around the pairs, so this is **paired, not quiet** — and the
b2 row pair was hit by contention (b2 doc 5345 ms, haiku 2248 ms, 29x37 prompt 1346 ms; slice rows
repeated within ~2 % across all 3 boots). Use b1/s1 and b3/s3 as the clean pairs; medians below are
over the clean base rows (b1, b3) and all three slice rows.

| row | prompt_n | prefill ms base / slice | decode ms base / slice | decode tok/s base / slice | n | md5 (base / slice, 3/3 boots) |
|---|---:|---|---|---|---|---|
| 29x37 | 19 | 3709, 2365 / 271, 2368, 2570 | 65, 65 / 58, 59, 58 | 30.7, 30.9 / 34.4, 34.2, 34.2 | 3 / 3 | 390e9825 / same |
| haiku | 12 | 256, 218 / 205, 213, 249 | 1124, 1164 / 920, 938, 978 | 19.6, 18.9 / 21.7, 21.3, 20.5 | 23 / 21 | b9744b10 / a80f36de |
| 17x23 | 13 | 155, 152 / 149, 154, 153 | 139, 135 / 122, 124, 125 | 50.5, 51.8 / 57.3, 56.3, 56.2 | 8 / 8 | 78fde286 / same |
| hello | 5 | 70, 65 / 60, 72, 64 | 276, 272 / 247, 257, 253 | 25.4, 25.7 / 28.3, 27.2, 27.7 | 8 / 8 | a771e398 / same |
| code | 13 | 157, 151 / 149, 159, 158 | 2157, 2090 / 2189, 2170, 2167 | 58.9, 60.8 / 58.0, 58.5, 58.6 | 128 / 128 | 093ad835 / c2f6cbc4 |
| doc | 2337 | 3546, 3296 / 2524, 2762, 2999 | 3167, 3062 / 2877, 2888, 2790 | 40.1, 41.5 / 44.1, 44.0, 45.5 | 128 / 128 | aa2fb9db / d5769797 |

- **doc** (the acceptance row): `predicted_n` 128 both, but the token streams differ, so the step
  counts differ too: base 40 steps (`draft_n_accepted` 88 of `draft_n` 200) vs slice 43 steps (85 of
  210), 3/3 boots each. **Per-step is the stable number: 77.9 → 66.9 ms/step (−14.1 %)** (base
  b1/b3 79.2/76.5; slice 66.9/67.2/64.9). The 128-token wall follows as −7.6 % (3115 → 2877 ms;
  41.1 → 44.5 tok/s, +8.3 %) because the slice's variant needed 3 more steps. Against the row bench's
  −3.9 ms/step prediction for 43 calls x −0.09 ms: the paired per-step delta is larger than the
  attention row alone accounts for, and this is a paired-not-quiet serve (b2's base ran 133.6
  ms/step), so the per-step figure carries serve noise; the row bench is the isolated measurement.
- **code**: 31 steps (draft 97/150) → 33 steps (95/165); per-step 69.5 → 65.8 ms (−5.3 %), but with
  2 extra steps the 128-token wall is flat/+2.2 % (2123 → 2170 ms; 59.1 → 58.4 tok/s). The content
  variant also swapped (`093ad835` → `c2f6cbc4`, the code text 117's base row also produced), so the
  token stream is not the same text either.
- **small rows** (same steps both sides: 2 each for 29x37 / 17x23 / hello): 29x37 −10.8 % ms (30.8 →
  34.3 tok/s), 17x23 −9.5 % (51.2 → 56.3), **hello −7.7 %** (274 → 253 ms; 25.5 → 27.7 tok/s, +8.4 %)
  — range **−7.7 to −10.8 % ms, +8.4 to +11.0 % tok/s**. 29x37 prompt is the first request after boot
  in each serve (cold) — not comparable.
- **Determinism**: all three slice boots produced identical content per row (3/3 md5 equal);
  3 of 6 rows are byte-identical to base (29x37, 17x23, hello; same drafts on both sides). haiku
  (`predicted_n` 23 → 21; `draft_n_accepted` 6 → 5, `draft_n` 80 → 75; 17 → 16 steps), code and doc
  differ deterministically: `ds_attn_dec_sgmm` is not bit-exact to mh4 (rel_l2 4.05e-05, 47/196608
  bf16 diffs per M=6 call), so a greedy token can flip deep in a 128-token reply and the drafts that
  follow differ (doc 88/200 vs 85/210, code 97/150 vs 95/165); the code variant `c2f6cbc4` is the same
  text 117's base recorded.
- **No prefill regression**: `rec93b_prefill` kbench 16/16 (worst 7.390e-03) and `rec97` 4/4 on the
  prefill path, untouched by construction (`M >= 64` keeps nax / mh8 / mh4); doc prompt_ms varies
  2524-2999 slice vs 3296-3546 clean base in the same paired boots (page-cache noise, no slower row).


## Gate / notes

- **Gate history** (all PASS, three steps each — `build-host` 202 tests, `build-mac`, `smoke-mac`):
  `4a3b3d04e58512fd` on `3ac1c0b8` (first code, pre-race-fix); `a9226a991d65bb00` on `f3a28881`
  (code + rec121 fixture); `c939033adbc6e3a9` on `09be8da0` (report/Result/MEMORY, all pre-rebase).
  Rebased onto `mac/metal` @ `75192474` (123): `d9fa7fefd05a2228` on `0429a48f` (review-1 fix, 98.4 s
  — the metal changed) and `97bb7319d8978648` on `f98ec2c0` (rebase note). Review-2 fix:
  `5ad5a01835abf261` on `820c2f74` (33.4 s).
  Review-3 text fixes: **`50264c554fd23bac` PASS** on `9658a9b8` (33.1 s: `build-host` 25.5 s,
  `build-mac` 7.5 s, `smoke-mac` ok) — the build the kbench section above was re-run on.
  The commit after `9658a9b8` only writes this citation and those fresh counts into the report.
- The first `build-host` attempt hit the known ccache `__FILE__` quirk (`text_test`, `quant_test`,
  `recipe_test`); those three objects were rebuilt with `CCACHE_DISABLE=1`.
- Row-bench / kbench artifacts: host `~/.hermes/cache/scratch/m121` (`bench121.mm`, `b1.mm`,
  `craft121.py`, `kbfinal121.sh`, `pair121.sh`), Mac `~/m121` (`attn.metal`, `bench121`, `bench121_final.log`,
  `kbfinal121.sh`, `snap/`). `rec121_attn_dec.rkb` uses RKB1 v7, 1024 samples, sha256
  `bd6d6746d28e1966b1195ce94104e5d306e6fc3f0dd01560040d48f069f5db4c`, 24,126 bytes; manifest
  `data/kbench_rows/rec121_attn_dec.md`; coverage ratchets `kbench_rows_rec121_attn_dec_{libr4d,libref}.txt`.
- `:8000` Radiance daily (`cafdb79e`, pid 83545) untouched (battery vq logged); AMD `:8010` untouched;
  `:8020` killed after every row; TF not started/stopped. `deploy/mac/mac-daily.yaml` untouched
  (`api-key-env` stays commented). No merge.
- **Estimate check:** the row bench's −0.09 ms/call at M=6 (0.182 -> 0.091 ms) over 43 calls is
  about −3.9 ms/step before engine overhead; the paired battery above is the measured slice (per-step 77.9 -> 66.9 ms).
