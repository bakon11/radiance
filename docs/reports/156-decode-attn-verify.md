# 156 — decode verify attention: one key sweep per 16-head tile

**Branch:** `night/156-decode-attn-verify` (base `f3ae9dcd`)
**Verdict: partial — M=4 bar missed (expected 1.35× kernel+merge, measured 1.03–1.04×).**
`ds_attn_dec_sgmm_h16` is bit-exact vs `f3ae9dcd` over the whole fold band, default on behind
`RADIANCE_ATTN_DEC_ROW`, and cuts the M=5/M=6 kernel by 1.39–1.57×; at the acceptance M=4 fold
geometry it only reaches 1.03–1.04×, and the quiet `:8020` A/B shows no resolvable step delta
(greedy text matches). Lever, measurements and the reason the row-shared design lost are below.

## What the engine actually does (measured, not assumed)

The brief's premise was that the M=4 verify rows share one selected-key list. A probe in the
launcher (`RADIANCE_ATTN_DEC_ROW_DBG=1`, syncs and compares the topk rows) shows they do **not**:
on live requests every call printed `M=4 rows-equal=0 of 3` or `rows-equal=1 of 3` (64/64
calls). So a row-shared selected sweep would take its per-row reload path every time; a first
row-sharing implementation (`ds_attn_dec_sgmm_rows`, 4 rows × 8 heads, 256 threads, one key
stage when slot offsets agree) measured **0.60–0.80×** (slower) in `bench156.mm` and was
replaced. What is shared instead is across **heads**, the other lever named in 151/rc2-roadmap:
MLA gives all 64 heads one latent KV, so a 16-head threadgroup decodes every key block and its
block-table lookup once for two 8-head groups.

## Lever (one code change: `ds_attn_dec_sgmm_h16`)

`libr4d/r4d_ds41_attn.metal` + `libr4d/r4d_ds41_attn_metal.mm`:
- `ds_attn_dec_sgmm_h16`: 128 threads / 4 simdgroups × 128 dims; 16 heads a threadgroup (two
  8-head groups), grid `(splits, M * H/16)` so a group's splits are contiguous (needed for the
  fused-merge arrival wait). Each 8-key block is staged once per 16 heads (half the lf8 decodes
  and half the block-table/sel lookups of slice 121), the QK key-matrix load and the PV V load are
  shared by the two head groups, and the split's key offsets are precomputed into threadgroup
  memory before the block loop — the per-block dependent global loads measured **18 %** of the
  slice-121 kernel in ablations (key decode 24 %, QK mma 14 %, PV mma 11 %, barriers/rescale/exp
  ≈ 0). QK/PV accumulate into named `simdgroup_matrix`-free float2 structs with manually
  unrolled 16-chunk macros (a `float2[N]` array with `#pragma unroll` stayed a Metal alloca).
- Parts keep the slice-121 layout `[row][split][head] × 514 f32`; the fused fold merge calls the
  existing `ds_attn_sgmm_merge_part` with `nt = min(splits, 16)` merging threadgroups (one
  128-dim chunk a simdgroup, one head a threadgroup at the 16-split band), and the unfused path
  uses the existing merge kernel. No layout or epilogue change.
- Host gate: `S == 1`, M 2..6, `H % 16 == 0`, new split policy
  `min(16, 2 * attn_dec_splits(M,H))` ≥ 8 (M=4: 16; M=5/6: 16 instead of 12/10; parts bound
  `attn_dec_parts_max` covers the larger arm). Rollback / A-B knob **`RADIANCE_ATTN_DEC_ROW=0`**
  runs slice 121. Default on; the `:8020` serve with `RADIANCE_ATTN_DEC_ROW_DBG=1` printed the
  verify-band probe (`dec rows sel: M=4 ...`), proving the default path is the new branch.

## Row bench (`tools/bench156.mm`, committed `.metal` by sha256)

`bench156 base.metal new.metal [M] [splitsOld] [splitsNew] [tile=16]`: same-process old/new
Metal libs, random q/wc/cc/sel/cs, 15-buffer `ds_attn_dec_sgmm` launch, medians of 5 × 20
dispatches, `BITDIFF` after the timed runs. Geometry line: M=4 H=64 D=512 win=128 topk=512
ratio=2 lf8=1 NE=22528, `splitsOld=16 splitsNew=16`. Base `.metal` sha256
`e3a7c183…bcb4`, tip `ec0864dc…e8e5`. `FOLD` = fused fold epilogue (the daily path), `UNFUSED`
= kernel + standalone merge, `KERNEL` = parts only; each arm is run with both a shared-sel and a
per-row random sel (the new kernel ignores the difference).

| arm (M=4, s16) | old ms | new ms | ratio | bitdiff |
|---|---:|---:|---:|---:|
| FOLD (stable arm) | 0.0590 | **0.0565** | **1.043×** | 0 / 131072 |
| FOLD (shared-sel arm, old noisy) | 0.0741 | 0.0651 | 1.139× | 0 / 131072 |
| UNFUSED | 0.0568 | **0.0551** | **1.031×** | 0 / 131072 |
| KERNEL | 0.0447 | **0.0433** | **1.032×** | 0 / 131072 |

**M=4 ≥ 1.35× is MISSED** (1.03–1.04×; even the noisy shared-sel arm only reaches 1.14×).
Across the band (same splits both arms; `M=5/6` at 16 splits = the new host policy, with the
old arm's 8-head kernel at slice-121's 16; `bitdiff` 0 everywhere):

| M | splits | FOLD old → new | ratio | KERNEL old → new | ratio |
|---:|---:|---|---:|---|---:|
| 2 | 16 | 0.0538 → 0.0520 | 1.03× | 0.0388 → 0.0371 | 1.04× |
| 3 | 16 | 0.0557 → 0.0542 | 1.03× | 0.0406 → 0.0394 | 1.03× |
| 4 | 16 | 0.0590 → 0.0565 | 1.04× | 0.0447 → 0.0433 | 1.03× |
| 5 | 16 | 0.0776 → 0.0592 | **1.31×** | 0.0621 → 0.0446 | **1.39×** |
| 6 | 16 | 0.0900 → 0.0626 | **1.44×** | 0.0734 → 0.0474 | **1.55×** |

Against the slice-121 policy splits (M=5 s12, M=6 s10) the fold gain is ~1.10–1.12× because the
16-split parts traffic doubles; the 1.31×/1.44× rows are what the new host policy runs.

Why M=4 stays at ~1.03×: slice-121 is latency-hiding bound, not key-decode bound. Ablations on
`f3ae9dcd` at M=4 s16 (kernel arm): no key decode 0.819×; no block-table lookup (`koff`) 1.18×;
no QK mma 0.86×; no PV mma 0.81×; no part stores ≈1.0 neutral; no barriers 0.97×; no exp 1.00×;
no QK loads 1.03×. The 16-head tile halves key + koff work (−9.2 µs of 35.5 µs compute) but also
halves the threadgroup count (512 → 256 at s16) and doubles the per-warp QK/PV chain; measured
floor with key+koff removed is 0.032 ms for h16 vs 0.0255 ms for slice-121, so the 2× head-group
compute per warp plus lower occupancy eats the save. An 8-simdgroup variant (256 threads, 64-dim
slices) was 0.60–0.80× (8-warp threadgroup barriers cost ~10 µs alone: removing them moved the
kernel 0.054 → 0.044). M=5/6 win because slice-121 pays its per-row key sweep on 4–6× more
threadgroups while h16 amortises it across 16 heads.

## Quiet `:8020` A/B (same build, `RADIANCE_ATTN_DEC_ROW=0` vs default)

Daily `:8000` stopped before any Mac work and kept down; fresh serve per arm on `:8020`
(`deploy/mac/mac-daily.yaml`, port 8020, spec ON as daily). One probe prompt, 120 greedy tokens
(temperature 0), 4 requests per arm (`~/m156/ab_old*.txt`, `~/m156/ab_h16*.txt`,
logs `ab_old.log` / `ab_h16.log`):

| arm | wall s (r2/r3/r4) | tok/s | content md5 |
|---|---:|---:|---|
| ROW=0 (slice 121) | 2.761 / 2.753 / 2.752 | 43.47–43.60 | `4a205da2d96f7a8742c0b16ebf7bdbe3` |
| default (`h16`) | 2.761 / 2.752 / 2.753 | 43.47–43.60 | `4a205da2d96f7a8742c0b16ebf7bdbe3` |

**Greedy text matches exactly** (md5 identical in all 8 responses). **Step gain 0.0 %** —
misses the ≥ 2 % bar: attention is 0.058 ms × 43 layers ≈ 2.5 ms of a ≈ 23 ms/token step and a
1–2 µs/layer kernel cut is ~0.3 %, below the 1 ms wall-clock resolution. (The A/B ran on the
build before the M=5/6 split-policy tweak; M=4 is unchanged by it.)

## kbench

New committed fixture `data/kbench_rows/rec156_attn_dec_h16.rkb` (+ `.md`), 74 cases recorded
from the container graph (`--op attn_sparse_sink --max-tok 512 --max-cases 1`, libref oracle,
sha256 `35a0d569…9ee36`). Replay:

    rad-kbench --home build/radiance_home --kernels libr4d,libref --ref libref \
        --fixture data/kbench_rows/rec156_attn_dec_h16.rkb --all-rows --coverage data/kbench_rows

**144 checked, 144 passed, 0 failed, 0 skipped, 0 diverged, 0 capped, 4 vacuous; worst rel_l2 =
4.236e-04.** Coverage ratchets `kbench_rows_rec156_attn_dec_h16_{libr4d,libref}.txt` committed;
`kbench_rows_kernels_libr4d.txt` regenerated unchanged (`ds41_attn_sparse_sink_d512_bf16`).
`rec140_attn_dec.rkb` still replays 12/12, worst 5.307e-05.

## Gate

`radiance-mac` **PASS digest `ffea16f142847eaa`** on `dd62895b` (the code tip: `build-host` 197
tests / 2 skipped, `build-mac` rc 0, `smoke-mac` `radiance-on-mac-ok`; 33.7 s with ccache warm).
Default-on proof on that build: `:8020` with `RADIANCE_ATTN_DEC_ROW_DBG=1` answered a live
request and printed `[libr4d metal] dec rows sel: M=4 rows-equal=0 of 3` (the new branch ran).
The commit after the gate edits only this report, the task Result and the MEMORY line.

## Mac state

- Build: `scripts/mac/mac-build.sh` rc 0 (`RAD_WITH_FFMPEG=AUTO`), several iterations; final
  build from the gate run.
- `:8020` killed; `:8000` daily left DOWN (parent restarts); `:8010` untouched.
- One key sweep per 16-head tile, no merge, no main/mac/metal push.
