# 185 — Mac prefill attention: 4-simdgroup shared-tensor tile (`attn_sparse_sink`) — NO-CHANGE

**Status:** done — bench-only NO-CHANGE (no `libr4d/*` change); gate PASS `89fbda8a4269ee2d`
on tip `99f3764e` (build-host + build-mac + smoke-mac); pushed fork, no merge
**Branch:** `night/185-mac-attn-4sg` (base `mac/metal` @ `9ea94749`)
**Date:** 2027-01-01

## What

The 4-simdgroup shared-tensor attention tile was the next lever after 165c for the
`attn_sparse_sink` family (~13.9 % of the 130k prompt). Both prototypes were benched
against the current K=32 wide kernel `ds_attn_sparse_sink_nax_lf8_ws` (M=6144 H=64
D=512 win=128 topk=512 lf8; 515.4 GFLOP/call; quiet baseline 7.5–8.1 ms = 67.5 /
63.5 TFLOPS on `~/m165c/bench165`). Neither cleared the 1.20× row bar; both were
~2–2.5× slower. Tree stays unchanged (NO-CHANGE), tree `.metal` sha256
`5d1982a9b71d41a5874ff16c67b6b786d5f3cfbe5757de823dc831520c73d71d`.

## Candidate designs

- **A** — 4-simdgroup shared-tensor QK/PV tile, a head's 32 keys split 16/16 across
  sgroups 0/1, 2-way cross-sgroup reduce and 4-lane shuffles; QK/PV cooperative
  input tensors (`matmul2d<16×32×512, execution_simdgroups<4>>` class).
- **B** — same 4-simdgroup class but keys staged in 16 KiB chunks (one 32-key head
  chunk at a time), PV destination cooperative (`tools/arm185_b.metal`, appended to
  the repo metal by `tools/bench185.mm`).
- **C** — B plus a 16-key cooperative tile (`matmul2d` 16×32×512 on 16-key steps),
  meant to cut the fast copy path; also slower.

## Row bench — `tools/bench185.mm` (M=6144, 5 reps, min, same binary/run)

`~/m185/bench185 repo185.metal tools/arm185_b.metal 6144`:
```
arm      ratio1 ms   base     cand/base   ratio2 ms   base     cand/base
4sg_a     17.51      7.51      2.33×       16.82      ~8.1     ~2.1×
4sg_b     18.73      7.55      2.48×       17.69      8.10     2.18×   (quiet run)
4sg_b     21.77      9.11      2.39×       20.54      9.81     2.09×   (busy run, repo185 sha)
4sg_c     29.32      9.33      3.14×       26.83      9.93     2.70×   (busy run)
```
Bar: candidate must be ≥ 1.20× faster than base; best is ~0.48× (2.1–2.5× slower).
No arm lands. Probe context (same Mac, `~/m185/mspeed*.mm`): isolated cooperative
matmul2d tiles reach 120–124.8 TFLOPS (`psh16pad` 2.07 ms), and a dev-tensor-only
variant of B ran 5.41 ms (95.3 TFLOPS) but was **not** numerically correct
(`rel_l2 1.0e+00`, maxabs 1.69e+38) — so the gap is integration/layout correctness
cost, not tile peak; not usable in this slice.

## Exactness (for the record; no kernel landed)

B/C match the reference on 201,326,592 outputs to `bitdiff 106187` (`rel_l2
3.055e-38`, `maxabs 1.280e+02`, zero non-finite), i.e. only rounding/summation order
from the cross-sgroup reduce; ratio2 `bitdiff 102134`, `rel_l2 2.995e-38`. A's
bitdiff is the same. Had an arm cleared the bar, kbench floors would have been
required; none landed so the tree and all floors are unchanged.

## Why NO-CHANGE

- The shared-tensor tile's `matmul2d` peak is high in isolation but the full
  attention tile still spends most time in staging/softmax/partial phases; B's
  correct path is 27.5 TFLOPS vs base 67.5 TFLOPS (2.45× slower).
- 165b/c ablations had only 4–15 % in barriers/partial loads; a 4-sg tile adds
  cross-sgroup traffic that throttles those same phases; B's dev-tensor fast path
  (95 TFLOPS) is wrong, landing it would need a layout fix that is beyond bench-first.

## Files

- `tools/bench185.mm`, `tools/arm185_b.metal` (prototype B; C is the same harness
  with the 16-key arm snippet)
- `docs/reports/185-mac-attn-4sg.md`
- `tasks/185-mac-attn-4sg.md`
- `MEMORY.md`

## Next levers

- The evidence still favors the **8-row MoE tail** (pad8 recover 4.36 %, 184 audit)
  or a dense-`gemm_nt_ggml` / indexer follow-up, not another attention tile retry.
