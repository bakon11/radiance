# 148 — long-context prefill: dense family on Metal 4 tensor ops

**Status:** done · **Size:** M · **Branch:** `night/148-prefill-dense`
**Base:** `mac/metal` @ `21e556af`, rebased clean onto `7638990b` (merge 151) before the Mac turn — the
expected `r4d_ds41_ggml_metal.mm` conflicts from 150/153 did not occur; no commit in the main checkout.

## What

`gemm_nt_f32` (router projection `N=384 K=5120`, f32 weights; `attn_compressor_kvg` `N=1024 K=5120`,
bf16 weights) was still on the scalar one-warp-four-column FP32 body (`ds_gn_c4_body<float/ushort,8,true>`,
P_GF6/P_GB6), so every prefill chunk paid ~275 ms of pure FP32 ALU for 43 calls. Slice 148 adds
`ds_nax_gemm_nt_f32`: a Metal 4 tensor-op GEMM (`matmul2d_descriptor(64,128,32,false,true,true,
multiply_accumulate)`, `execution_simdgroups<4>`, 128 threads, 64×128×32 tile) for **M ≥ 64** with
half-staged bf16 activations and bf16 **or f32** weights and an f32 tensor accumulator stored by
`cT.store` (the proven slice-93 half-staged MMA shape). `wmode` (0 bf16 W, 1 f32 W) is appended to
`DsDenseGemm`; weights stage as half once per tile (f32 rounds to half: rel_l2 ~2e-4; bf16 is exact
inside half's normal range). Decode/small bands (M < 64; M ≤ 6, 7..63) and the whole `gemm_nt_ggml`
(q128 int8 / ggml) family are untouched; rollback **`RADIANCE_DENSE_F32_NAX=0`** (default on, read once).
The library is now compiled with `MTLLanguageVersion 4<<16` (fallback to old options) and the new pipe
is optional in `metal_init` so a pre-Metal-4 SDK keeps the old path.

## Row bench — committed `libr4d/r4d_ds41_dense.metal` (sha256 `db017c6d…`) + `tools/bench148.mm`

Command (from the repo root on the Mac, header of `tools/bench148.mm`):

    clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation tools/bench148.mm -o /tmp/bench148
    /tmp/bench148 libr4d/r4d_ds41_dense.metal

`bench148b.log` (median of 4 rounds of 4 queued dispatches, old bucket vs new kernel, real shapes):

| weights | M | N | K | old ms | new ms | speedup | rel_l2 | nonfinite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 6144 | 1024 | 5120 | 20.418 | 1.337 | 15.28× | 6.188e-07 | 0 |
| bf16 | 6144 | 384 | 5120 | 7.683 | 0.389 | 19.73× | 6.193e-07 | 0 |
| bf16 | 2337 | 1024 | 5120 | 7.777 | 0.408 | 19.06× | 6.177e-07 | 0 |
| bf16 | 6144 | 512 | 5120 | 10.039 | 0.427 | 23.49× | 6.184e-07 | 0 |
| bf16 | 1075 | 1024 | 5120 | 3.728 | 0.306 | 12.19× | 6.184e-07 | 0 |
| f32 | 6144 | 384 | 5120 | 7.666 | 0.432 | 17.73× | 2.133e-04 | 0 |
| f32 | 6144 | 128 | 5120 | 2.472 | 0.389 | 6.35× | 2.135e-04 | 0 |
| f32 | 1075 | 384 | 5120 | 1.349 | 0.358 | 3.77× | 2.125e-04 | 0 |

## Quiet `:8020` profile + A/B (Mac shared tree `~/ai/src/radiance-mac`, daily `:8000` down whole window)

Profile: `profile-ops: true` + `RADIANCE_PROFILE_EVERY=1` on a temp copy of `deploy/mac/mac-daily.yaml`
(port 8020), fresh `p130k` (130 064 prompt tokens, max_tokens 4, spec ON, temperature 0). Same-window
paired arms, same binary: `RADIANCE_DENSE_F32_NAX=0` (c0) vs default on (b1).

| 130k per 6 144-token chunk (mean of 19 full chunks, `parse_prof.py` deltas) | base c0 | lever b1 | delta |
|---|---:|---:|---:|
| `gemm_nt_f32` | 275.82 ms | 21.95 ms | **−92.04 %** |
| `gemm_nt_ggml` | 572.70 ms | 565.95 ms | −1.18 % (noise) |
| **dense family sum** | **848.52 ms** | **587.89 ms** | **−30.72 %** |

Profile rows, one chunk: compressor `N=1024 K=5120` 17.4 ms/call → 0.75 ms/call (3 calls/chunk);
router `N=384 K=5120` ~7 ms/call → 0.32–0.43 ms/call (40 calls/chunk; the 2.4 ms rows are first-touch
outliers). **Acceptance ≥12 % met; stretch ≥20 % met.**

Whole-request `prompt_ms` at 130k (fresh, 130 064 prompt tokens):

- profiled pair: **82 832.9 → 77 247.0 ms (−6.75 %)**
- unprofiled pair (same build, clean state `already held` 29.12 GiB): **82 671.3 → 77 400.3 ms (−6.38 %)**;
  a first unprofiled base run read 91 330.0 ms in a contaminated memory state (`already held` 193.01 GiB)
  and is reported separately, not paired. Unprofiled base vs lever content md5 identical
  (`b4892c858d370a8376d9c5674ed8e573`).
- **Stretch ≤64 s NOT met** (77.4 s unprofiled; the lever is ~6–7 % of the prompt, not 20 %).

22k check (fresh 22 081 prompt tokens, profiled pair): **14 599.2 → 12 446.7 ms (faster −14.75 %)**;
no regression >2 % (bar passed). Unprofiled default-on fresh 22k 12 362.9 ms.

Determinism (recorded): the same greedy 22k request issued 3 times in one process returned identical
content `Here are the remaining` with md5 `b4892c858d370a8376d9c5674ed8e573` on every call
(`det0` fresh prompt_ms 12 362.9, `det1/det2` cache-hit 17-token prompt); the same md5 is returned on
the base arm (`c0` unprofiled) and the lever arm (`u1`) at 130k, so the f32→half router rounding did
not move the completion.

## Kbench floors (Mac `build/bin/rad-kbench --home build/radiance_home --fixture <f> --all-rows`)

| fixture | checked / passed | worst rel_l2 |
|---|---:|---:|
| rows_ggml | 22 / 22 | 1.824e-06 |
| rec78 | 40 / 40 | 4.418e-05 |
| rec91c_attn | 144 / 144 | 4.236e-04 |
| rec91c_attn_m3 | 56 / 56 | 1.404e-04 |
| rec74 `--op index` | 10 / 10 | 0.0 |
| rec93b_prefill | 16 / 16 | 1.886e-02 |
| rec97_nax_i8 | 4 / 4 | 1.886e-02 |
| rec113_dec256 | 8 / 8 | 1.652e-05 |
| rec116_slots | 8 / 8 | 7.785e-05 |
| rec121_attn_dec | 8 / 8 | 5.307e-05 |
| rec140_attn_dec | 12 / 12 | 5.307e-05 |
| rec141_fuse | 14 / 14 | 1.952e-04 |

All floors pass (no failures; `--all-rows`). None of the existing fixtures record `gemm_nt_f32`.

## New fixture — `data/kbench_rows/rec148_dense_f32.rkb` (+ manifest `.md`, coverage rows)

Recorded on the Mac from the container's declared graph:
`rad-kbench -m <model.rad> --op gemm_nt_f32 --max-tok 65 --max-cases 1 --record rec148_dense_f32.rkb`
(46 cases, 221 322 B, sha256 `9848272e…`; recording's own model run: 23 checked / 23 passed against
libref, worst rel_l2 2.071e-04). Replay:

    rad-kbench --home build/radiance_home --fixture data/kbench_rows/rec148_dense_f32.rkb --all-rows \
        --coverage data/kbench_rows

Default (new kernel): **92 checked, 92 passed, 0 failed, worst rel_l2 = 2.640e-04** (46 guarded cases;
bf16-weight compressor rows exact in half, f32-weight router rows half-rounded). Rollback
`RADIANCE_DENSE_F32_NAX=0`: 92/92, worst rel_l2 = 1.857e-06 — the fixture separates the two paths and
confirms the new kernel's f32-weight answer against libref. M sweep reaches M=64/65 so the M≥64 launcher
guard is covered beside narrow tails.

## Gate

`bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo <worktree>` — **PASS
`f15c78fac253d25e`** on `88b4b613` (3 steps, 150.3 s: build-host 145.06 s, build-mac 5.08 s,
smoke-mac `radiance-on-mac-ok`); evidence `harbor/.harbor/evidence/2026-12-27T14-25-01-060Z-radiance-mac-f15c78fac253d25e.json`.

## Files

`libr4d/r4d_ds41_dense.metal`, `libr4d/r4d_ds41_dense_metal.mm`, `tools/bench148.mm`,
`data/kbench_rows/rec148_dense_f32.rkb`, `data/kbench_rows/rec148_dense_f32.md`,
`data/kbench_rows/kbench_rows_rec148_dense_f32_libr4d.txt`,
`data/kbench_rows/kbench_rows_rec148_dense_f32_libref.txt`, `docs/reports/148-prefill-dense.md`,
`tasks/148-prefill-dense.md`, `MEMORY.md`.

## Risks / not measured

- Router weights are f32 and are rounded to half for the MMA (rel_l2 ~2.1e-4 vs the scalar f32 path);
  on the real container the 22k/130k greedy content md5 is identical to the old path and libref agrees
  (2.64e-4 worst on the new fixture), but logit-level ties on a different prompt could in principle
  flip a top-k route — rollback `RADIANCE_DENSE_F32_NAX=0` restores the old f32-W bucket.
- The A/B numbers are profiled (profile-ops sync overhead); unprofiled pairing at 130k was run once
  clean (base 82.67 s, lever 77.40 s) and one base read at 193 GiB `already held` was contaminated.
- Stretch (130k `prompt_ms` ≤ 64 s) not met; the remaining prompt is dominated by `index_score`,
  `moe_gemm_ggml`, `gemm_nt_ggml` q128, `attn_sparse_sink` and `mhc_*` (other slices).
