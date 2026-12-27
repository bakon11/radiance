# 119 — dense decode chains: TF's 32-chain + 5-step-tree order

**Result:** replaced `gg_warr_m*`'s serial smem tail (lanes 0..M-1 adding 4×32 dependent sums per
32-unit chunk = 640 dependent adds per output row at K=5120, only M of 32 lanes busy, 3 KiB
threadgroup memory + 2 barriers/chunk) with **32 independent lane chains + a 5-step
`simd_shuffle_xor` tree** in `libr4d/r4d_ds41_ggml.metal` (`gg_warr_row`, M=2..6 bf16/f32;
`gg_g8_m*` shares the body and drops its smem too): lane l accumulates the four 8-value group
sums of its 32-value weight units U = l, l+32, ... in `gg_dot`'s (unit, group) order, then a
5-step tree (xor 1,2,4,8,16) reduces the 32 lanes; no threadgroup memory, no barrier. Also
moved the `129280x5120` logits head off slice 112's column kernel onto the new order (it wins
1.15× there) and deleted the now-unused `gg_col_m*_f32` kernels; `32768x1280` engram_kv stays on
the 112 bf16 column kernel (still 1.38× faster). Row bench (M=6 real shapes): **1.19–1.75×**
across 524 calls = **−5.65 ms/step predicted** (19.93 → 14.28 ms), against 78.2 ms/step 112
base; deterministic re-baseline (0–0.2 % of bf16 outputs differ, ≤15 bf16 ulp, rel_l2 ≤1.3e-6;
f32 logits rel_l2 4.7e-7). Paired quiet battery (`b1/s1`, `b2/s2`, both pairs accepted): per-step
decode **−4.8 to −5.4 ms/step (−7.0 to −7.4 %)** on every prompt; content re-pinned on `code`
(`093ad835 → c2f6cbc4`) and `doc` (`aa2fb9db → 45578d2c`), 4 of 6 unchanged; kbench rows_ggml
22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144, rec97_nax_i8 4/4; gate PASS; no
merge.

## What changed

- **`libr4d/r4d_ds41_ggml.metal`** — `gg_warr_row<T, M, F32>`: one 32-lane threadgroup per
  output row; lane `l` owns the chain of weight-unit indices `UU = l, l+32, ...`
  (`U = K/32`); per unit it does the same `Q::load` + `dec<0..3>` as before and adds each
  8-value group sum `sv` (the same 8-term FMA chain as `gg_dot_group`) into `acc[m]` in
  (unit, group) order; after the loop a 5-step `simd_shuffle_xor` tree (1,2,4,8,16) per row;
  lane 0 stores bf16/f32. `gg_warr_type_t` / `GG_WARR_KERNEL` / `GG_G8_KERNEL` drop the
  `gb` threadgroup buffer; `gg_g8_m*` shares the body. Same kernel names, same launch grid
  (`N` groups × 32 threads).
- **`libr4d/r4d_ds41_ggml_metal.mm`** — comment updates; column gate narrowed to
  `!logits && N >= 16384 && K <= 2560` (32768×1280 engram_kv only); logits (129280×5120, f32)
  now takes `gg_warr_m6_f32`; `g_pipe_col` is `[5]` (bf16 only).
- **`libr4d/r4d_ds41_ggml_dec.metal`** — deleted the 5 `gg_col_m{2..6}_f32` kernels (no caller
  left) and updated the `gg_col_body` comment (it is no longer `gg_warr_row`'s order).

Why the chains are over units and not literally `k ≡ l (mod 32)` elements: the quantized
formats decode a 32-value unit per lane (`q6_K`/`q5_K`'s unit is even permuted inside the
256-value block), so the unit is the natural chain granule; a literal per-element `k mod 32`
variant was benched and lost (see below). `M=1` (`gg_mv_rows`) and `M>=64` (`gg_tile_*` prefill)
are untouched.

## Row bench first (`~/m119/bench119`, Mac, M=6)

Old = `gg_warr_m6_bf16`/`gg_g8_m6_bf16` at `52049b15`; new = the landed kernel. Medians of 5
rounds × 200 launches (40 for the g8 batch), warm buffers, `~/m119/rowbench.txt`. `bitdiff` is
bf16 raw-word diffs vs old on the same random-weight inputs (one sample).

| shape (calls/step) | old ms | new ms | speedup | Δ ms/step | bitdiff / outputs (max ulp) | rel_l2 |
|---|---:|---:|---:|---:|---|---:|
| 1024×4096 q6_K g8×8 (216 → /8) | 0.0143 | 0.0120 | 1.19× | −0.50 | — | — |
| 1024×4096 q5_K g8×8 (104 → /8) | 0.0149 | 0.0122 | 1.22× | −0.28 | — | — |
| 5120×8192 q6_K (27) | 0.1229 | 0.0769 | **1.60×** | −1.24 | 15/30720 (2) | 6.3e-7 |
| 5120×8192 q5_K (13) | 0.1315 | 0.0767 | **1.71×** | −0.71 | 22/30720 (1) | 6.9e-7 |
| 5120×2304 q6_K (27) | 0.0412 | 0.0312 | 1.32× | −0.27 | 6/30720 (3) | 5.6e-7 |
| 5120×2304 q8_0 (13) | 0.0467 | 0.0311 | 1.50× | −0.20 | 5/30720 (8) | 1.2e-6 |
| 4608×5120 q6_K (27) | 0.0723 | 0.0459 | 1.58× | −0.71 | 7/27648 (1) | 4.1e-7 |
| 4608×5120 q8_0 (13) | 0.0862 | 0.0493 | **1.75×** | −0.48 | 10/27648 (1) | 5.0e-7 |
| 1280×5120 q6_K (27) | 0.0308 | 0.0200 | 1.54× | −0.29 | 1/7680 (1) | 3.0e-7 |
| 1280×5120 q5_K (13) | 0.0307 | 0.0205 | 1.50× | −0.13 | 2/7680 (1) | 4.3e-7 |
| 512×5120 q6_K (27) | 0.0246 | 0.0187 | 1.32× | −0.16 | 0/3072 (0) | 0 |
| 512×5120 q5_K (13) | 0.0260 | 0.0185 | 1.41× | −0.10 | 0/3072 (0) | 0 |
| 25600×6144 q6_K (2) | 0.3850 | 0.2643 | 1.46× | −0.24 | 49/153600 (15) | 1.1e-6 |
| 129280×5120 logits q6_K f32 (2) | 1.2334* | 1.0679 | 1.15× vs col | −0.33 | 725103/775680 (f32 1-ulp) | 4.7e-7 |
| 32768×1280 engram_kv q6_K (27) | 0.1314 old warr | 0.1150 new warr | 1.14× | (0) | 29/196608 (2) | 3.5e-7 |
| 32768×1280 engram_kv q5_K (13) | 0.1430 | 0.1130 | 1.27× | (0) | 38/196608 (4) | 4.6e-7 |

\* logits base is slice 112's `gg_col_m6_f32` (1.2334 ms; old `gg_warr_m6_f32` = 1.5468 ms =
1.45×). Sum over the 524 calls that move: **−5.65 ms/step** (19.93 → 14.28 ms = −7.2 % of 78.2).
The 40 calls of 32768×1280 stay on slice 112's bf16 column kernel (`gg_col_m6_bf16` 0.0833 ms,
1.38× faster than the new chain; exact `gg_dot` order) — unchanged. `M=2..5` on 5120×8192 q6_K:
2.04× / 1.74× / 1.59× / 1.71× (M=6 1.60×). `rec97_nax_i8` 4/4 worst 7.390e-03.

### Variant benched and dropped — literal `k ≡ l (mod 32)` element chains

A per-lane-element TF `mv` order (each lane `l` accumulates `k = l, l+32, ...`; direct
per-element raw loads for q6_K/q5_K/q8_0, `Q::load`+`dec` fallback for iq types) was benched on
the same harness (`~/m119/ggml_tf.metal`): **1.16×** 5120×8192 q6_K, **1.09×** 4608×5120 q6_K,
**0.82×** 5120×2304 q8_0, **0.93×** logits f32, **0.48×** g8 1024×4096, **0.30×** iq2_xxs — it
loses because one element needs ~1.4 raw word loads against 0.28 for a shared 32-value unit
decode (and 8 distinct words per warp per block). Also re-benched, still slower: `gg_mvb`
(threadgroup-per-row) and the column kernel on every narrow-N shape (0.07–0.33×). Landed the
unit-chain variant instead.

## kbench (`~/m119`, `--kernels libr4d,libref`, slice build)

- `rows_ggml.rkb` **22/22**, 0 failed, worst `1.824e-06`
- `rec78.rkb` **40/40**, worst `4.418e-05` (40 capped)
- `rec91c_attn_m3.rkb` **56/56**, worst `3.261e-09` (4 vacuous, 180 capped)
- `rec91c_attn.rkb` **144/144**, worst `1.161e-04` (4 vacuous)
- `rec97_nax_i8.rkb` **4/4**, worst `7.390e-03`

All identical to the 109/110/112 floors; no new row name (the kernel sits inside
`gemm_nt_ggml`) and no prefill/tensor-path change.

## Paired quiet battery (`~/m119/warm`, pairs `b1/s1` and `b2/s2`)

Snapshots `~/m119/snap_base` (`mac/metal` `52049b15`) and `~/m119/snap_slice` (code commit);
both `mac-daily.yaml` copies pointed at their own `radiance_home` (`api-key-env` stays
commented). `:8020` only, killed after each row; the `:8000` Radiance daily stayed live and
untouched, `vllm:num_requests_running` 0 at every row start/end; `maxq=maxv=0` on all 137
samples; held/elastic 176.3/308.6 GiB and 176.5/308.4 GiB. Window UTC 20:32:57–20:33:38 (pair 1)
and 20:35:14–20:35:53 (pair 2); `~/m119/warm/pair119.log`.

| row | base ms (b1/b2) | slice ms (s1/s2) | base steps | slice steps | base ms/step | slice ms/step | Δ ms/step | content md5 base → slice |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 29x37 | 64.8 / 64.6 | 59.8 / 59.0 | 1 | 1 | 64.8 | 59.4 | −5.4 | `390e9825` same |
| haiku | 1034.3 / 1034.3 | 956.1 / 954.3 | 16 | 16 | 64.6 | 59.7 | −4.9 | `b9744b10` same |
| 17x23 | 134.6 / 134.9 | 124.4 / 124.1 | 2 | 2 | 67.3 | 62.1 | −5.2 | `78fde286` same |
| hello | 271.1 / 271.3 | 187.5 / 187.1 | 4 | 3 | 67.8 | 62.4 | −5.4 | `a771e398` same |
| code | 2077.4 / 2077.1 | 2310.0 / 2303.5 | 30 | 36 | 69.2 | 64.1 | −5.1 | `093ad835 → c2f6cbc4` (len 482→480) |
| doc | 2975.1 / 2973.3 | 2909.1 / 2901.5 | 40 | 42 | 74.4 | 69.2 | −5.2 | `aa2fb9db → 45578d2c` (len 469→394) |

- **Per-step decode −4.9 to −5.4 ms/step (−7.0 to −7.4 %)** on every row, matching the row
  bench's −5.65 predicted. The fixed-content rows: 29x37 +8.9 %, haiku +8.2 %, 17x23 +8.4 %,
  hello 4→3 steps.
- **Content re-baseline (the dense path moves a few ulp)**: 4 of 6 contents identical
  (`390e9825`, `b9744b10`, `78fde286`, `a771e398`); `code` and `doc` re-pin and are
  deterministic across both pairs. `doc` flips at char 77 (`cut` → `shrink` KV VRAM); `code`
  ends `Method 4: Using Recursion` → `Using a While Loop with Indexing` at char 439.
- Because the re-pinned content changes DSpark draft acceptance, raw tok/s is **doc
  43.02 → 44.06 (+2.4 %)** and **code 61.62 → 55.49 (−10.0 %)** keyed on steps 30→36 for code
  (doc 40→42); the verify kernel itself is 7 % faster per step on the same content — this is
  content luck, not a kernel regression (the 4 identical-content rows all gain 8-9 %).
- **Prefill parity** (M≥64 tiled path untouched): doc prompt 2495.7 / 2494.1 → 2493.8 / 2500.7
  ms; code 151.0 / 150.9 → 151.0 / 150.4; 17x23 151.1/150.8 → 150.4/150.1; haiku 215.5 →
  207.9; hello 65.5 → 60.4. 29x37's first request is disk-cold on both sides (283 vs 1869 ms).

## Gate

- Code gate **`9bff9912196b26ad` PASS** on `e026e198` (build-host 22.3 s, build-mac 5.8 s,
  smoke-mac 0.15 s `radiance-on-mac-ok`); report/task/MEMORY final gate
  **`f7937bea1948b8c4` PASS** on `09d96a0f` (27.1 s).
- Host build + tests (177/177; the ccache `__FILE__` text/quant/recipe objects rebuilt with
  `CCACHE_DISABLE=1`, no repo change), Mac build (`scripts/mac/mac-build.sh`), smoke
  `radiance-on-mac-ok`.
- `:8000` daily left alone (the stale 02:57 serve-loop that was failing to bind :8000 and
  reloading 161 GiB every 10 s during the window was stopped: `kill 44943` — only the 14:10
  daily `42059` kept the port). TF parked/untouched; AMD `:8010` untouched; `:8020` killed.

## Files

- `libr4d/r4d_ds41_ggml.metal` — `gg_warr_row` 32-chain + 5-step-tree body, `gg_warr_type_t`,
  `GG_WARR_KERNEL`, `GG_G8_KERNEL` without the threadgroup buffer
- `libr4d/r4d_ds41_ggml_metal.mm` — logits on `gg_warr_m6_f32`; col gate narrowed to
  non-logits 32768×1280; `g_pipe_col[5]` bf16 only
- `libr4d/r4d_ds41_ggml_dec.metal` — deleted `gg_col_m{2..6}_f32`
- `docs/reports/119-dense-decode-chains.md`, `tasks/119-dense-decode-chains.md`, `MEMORY.md`

## Risks / open items

- Deterministic re-baseline: 0–0.2 % of bf16 dense outputs move 1–15 bf16 ulp, f32 logits
  move last-ulp (rel_l2 4.7e-7); greedy contents re-pinned on `code`/`doc` (`c2f6cbc4`,
  `45578d2c`), which is why code's raw tok/s reads −10 % despite −7.3 % ms/step.
- Two orders remain in the M=2..6 dense band: the new chain order (everything but
  `32768x1280`) and slice 112's exact `gg_dot`-order column kernel for `32768x1280` (kept: it is
  1.38× faster than the new chain there). The new canonical chain order is unit-granular, not
  TF's element-granular `k mod 32` (that variant benched 0.30–1.16×, see above); an M≥16
  `mv_mma` row would have to reproduce the unit-chain order or stay bit-equal only to itself.
- `M=1` (`gg_mv_rows`, digest path/spec-off verify) still runs the old `gg_dot`-order kernel
  with a serial tail; not in the T=6 spec-on profile, left untouched to keep this slice's
  scope to `gg_warr_m*`/`gg_g8_m*`.
- `moe_gemm_q` (6 calls in the 112 profile) is the separate mxfp4 `moe_gemm_mxfp4a8` row, not
  `gg_warr`; untouched.
- Two concurrent `:8000` servers during the afternoon were resolved by killing the stale
  restart loop; the daily PID `42059` was never touched.
