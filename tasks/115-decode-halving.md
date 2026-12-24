# 115 — decode step 2× design from TensorFold's decode kernels (host-only)

**Status:** ready
**Size:** S (design) · **Base:** `mac/metal` @ `3d3ccb1e` · **Branch:** `night/115-decode-halving`
**Host-only — no Mac serve, no battery, no gate. Reading + writing only (ssh `cat`/`grep` on TF's source is fine).**

## Why

Decode is ~39 tok/s doc, 2.91 tok/step ÷ 74.6 ms/step; 100 needs ~34 ms/step (see the chat math:
DSpark p≈0.7 caps at 3.3 tok/step). 110 proved launches aren't the wall; 112 is measuring the
per-family table now. This slice designs the actual "step 2×" work from the one reference that
already does it: **TensorFold on the same Mac**.

## What

Read TF's decode kernels (Mac `~/ai/tools/TensorFold-src`, read-only — `tfq6_dec_merged/1sg/split`,
`mv_mma.metal`, `fused.metal`, glue folding #11441, its MoE decode path) and our decode profile
(`docs/reports/109-decode-gemv.md`, `110-decode-launches.md`, `docs/plans/decode-parity.md`):

- How TF structures a decode step (kernels, fusion, tensor paths, what runs per layer) vs ours
  (`mhc_mix` 86 calls, `gemm_nt_ggml` 282, `moe_gemm_ggml` 80, logits, draft/verify).
- Which 2–4 concrete changes would take us from 74.6 ms/step to ~40 ms/step, in order:
  what, expected ms saved, effort, risk, bit-exact or re-baseline.
- Why our 109 tensor-GEMV missed the sparse band (1.7 rows/expert, matmul2d needs M≥8) and what
  TF does about that (grouping? different tile? rows-per-expert packing?).
- A ranked list of slice drafts (title, one-line scope, expected gain).

## Deliverable

`docs/plans/decode-halving.md` (60–120 lines) + Result in this task + `MEMORY.md` line; commit
+ push fork `night/115-decode-halving`; no merge.

## Constraints

- Read-only on the Mac (`ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`),
  don't touch the daily `:8000`, no builds/serves.
- TF source is Apache-2.0 reference: design steals allowed, credit noted.

## Deadline

Report by 11:00 CST.

**Result:** host-only design `docs/plans/decode-halving.md` (120 lines, docs-only, no gate/Mac) for
74.6 → ~40 ms/step off TF's decode kernels (source read on the Mac: `tfq6_dec_{merged,1sg,split}.metal`,
`tfq6_common.metal`, `mv_mma.metal`, `csa2_sgmm.metal`, `fused.metal`, `glue_tmp.metal`,
`layer.zig`/`attn.zig`/`moe_tfq6.zig`). TF is ~35 launches/layer (same order as our 1,334/step), so
110's lesson holds: the cut is per-lane work, not launches. Four changes, ≈ −33 ms: (1) MoE decode on
TF's slot kernel — `slots[]` (expert,start,cnt), grid over slots ×2 gate/up, 16 rows per 32-lane
simdgroup, 2 lanes/row, KS=8/6 in-threadgroup split-K, `m1`/`m2`/`m23`/`multi` cnt templates, fp16
group sums — plus `gu_reduce` and `down_reduce_combpost` (split-K reduce + SwiGLU × route + bf16 +
down prep; reduce + 8-group top-k tree + shared add + hc post): **−16** (moe_gemm 19.9→~8), re-baseline,
exact variant −6; (2) dense/logits on TF's 32-chain + 5-step-tree canonical order (`mv`) + an
`mv_mma`-shape `simdgroup_matrix` kernel at M≥16: **−6.5**; (3) decode attention on `csa2_attn_dec`
(1-sg/head, no smem) + `csa2_sgmm` (4-sg, 8×8, parts+merge): **−4**; (4) glue folds (`fold.prenormPost`,
`normq`, `kv` row) + same-shape projection wave batching: **−6 to −8, bit-exact**. 109's tensor GEMV
missed the sparse band because `matmul2d`'s 8-row tile is 79 % padding at 1.7 rows/expert and staging
dominated; TF uses no MMA in decode MoE at all (0 `matmul2d` in `tfq6_dec_*.metal`) — a non-staging
1-sg FMA matvec with per-expert grouping instead. Ranked slice drafts 116–120 (+121 parked spec);
112's wall table absent (not committed) → 109/110/96 numbers used and flagged as replaceable.
