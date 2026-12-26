# 137 — prefill MoE round 4: 128-K W4A8 apply lever (`gg_nax_moe_dev_iq2/iq3_q128`)

**Branch:** `night/137-prefill-moe-apply` · **Base:** `mac/metal` @ `52dc5422` (135 merged) ·
**Rollback:** `RADIANCE_MOE_Q128=0` (read once; restores the slice-134 `hot` kernel, and
`RADIANCE_MOE_HOT=0` / `RADIANCE_MOE_M2=0` still reach the 131/127 paths).

**Result.** Landed one apply lever — a 128-K W4A8 MoE block (slice 135's dense `q128`:
fold each 32-K unit's weight scale into the decoded int8 codes per 128-K block with a SWAR
fixed-point requant, then ONE `K=128` int8 `matmul2d` and ONE scale apply per block instead of
four). Engine A/B quiet `:8020` at 22k (profile-ops, `RADIANCE_MOE_Q128=0/1`, same binary):
`moe_gemm_ggml` family **877.9 → 849.8 ms mean of the three 6144-token chunks (−3.2 %, −28.1 ms;
895.1/869.7/869.0 → 858.9/845.7/844.9)**, tail chunk 778.2 → 755.7 (−2.9 %), `prompt_ms` 22k
11571.2 → 11537.6 (−33.6 ms, −0.29 %), doc 1804.7 → 1789.5 ms. Row bench `real` (T=36 871,
347 experts; old `hot` → new `q128`): gate_up iq2 17.86 → **17.30 ms (1.032×)**, gate_up iq3
19.49 → 19.17 (1.017×), down iq2 8.79 → 8.53 (1.030×), down iq3 9.55 → 9.28 (1.029×) — vs m2
18.36/20.31/8.98/9.83 that is 1.061×/1.059×/1.053×/1.059×. **Lossy** (per-32 weight scale → one
128-K scale): row-bench `rel_l2` 1.879e-2 (gate iq2/down iq2), 1.479e-2 (iq3), 0 non-finite;
kbench floors unchanged in pass/fail but prefill worst rel_l2 7.39e-3 → **1.886e-2** (rec93b_prefill
16/16, rec97_nax_i8 4/4; moe tolerance 3e-2). Greedy 4-token contents change (lossy).
**Goal ≥15 % family was NOT met** (measured −3.2 %): full-use micros show the apply is NOT ~60 % of
the kernel — the 127/134 partial-destination ablations DCE'd most of MPP `op.run`'s instructions
(see §2), and the kernel is dominated by the int8 `matmul2d` (~250 TOPS ceiling) + staging. The
named fp16 fold lever is ×0.74 (half MMA is 130 TFLOPS ≈ int8/2) and the ≤64-reg 16-warp kernel
×0.67–0.72 (MMA cost ∝ warps), both measured below.

## 1. What the kernel actually costs (full-use micros)

`bench137.mm` on the real dist (`real`: T=36 871, 347 experts, 43 zero, 55 >160 rows, 67 % of rows
in hot experts). Ablation pitfall found while probing: reading only `cg[0]` (or a few elements) of
a cooperative destination tensor lets the compiler drop most of the `matmul2d` work; reading the
storage through the MPP element accessor and reading the raw `thread` storage (verified identity:
`&cg[z]` offsets 0..63 == storage order) cost identical time, so a *full-use* micro reads every
lane element (`thread float* cd = (thread float*)&cg; sum cd[0..cap)`), and the output is summed
per thread (no per-element global stores).

| micro (grid 36×384, 256 t, 40 ops unless noted) | ms | rate |
|---|---:|---:|
| int8 64×128×32, cg[0] only (DCE — not real) | 1.20 | 242 TOPS |
| int8 64×128×32, **full 32 reads** | 1.20 | 242 TOPS |
| int8 64×128×64 / ×128, full reads | 2.35 / 4.60 | 247 / 252 TOPS |
| int8 128×128×32, full 64 reads | 2.29 | 253 TOPS (no free 2× for M=128) |
| half 64×128×64, 8 sg, full 32 reads | 4.47 | 130 TFLOPS |
| half 128×128×128, 8 sg, full 64 reads | 17.66 | 131 TFLOPS |
| half 128×128×64, 4 sg (DCE) | 0.78 | — (full-use rate untested) |
| int8 16×32×32 `execution_simdgroup` (layout probe) | — | layout `n = bn + 16*((G>>1)&1)+0..3, m = bm + 8*(G&1)`, `bn=4*(lane&1)+8*((lane>>3)&1)`, `bm=((lane>>1)&3)+4*((lane>>4)&1)`, cap 16 |
| M=128 8 sg output layout (half, M=128×128×64) | — | `n = bn + 32*((G>>1)&3)+0..3, m = bm + 8*(G&1) + 64*((G>>3)&1)`, cap 64 |

So the real kernel budget is: int8 MMA ≈ 8 ms (2.03e12 padded flops / 252 TOPS on the 43 104
padded rows), staging ≈ 4 ms, apply ≈ 2.5–4 ms, stores/barriers ≈ 1.5–2 ms. A full MoE i8 block
cannot gain 15 % by removing the apply alone.

## 2. Rejected levers (all measured on `gate` `real`, vs `hot`/`m2`, `bench137`)

| probe | result | why rejected |
|---|---|---|
| fp16 fold, staged A (xq→half) K=64, pair palette (f16h) | 24.67 vs hot 17.8 / m2 18.3 (**0.72–0.74×**), rel_l2 5.5e-3 | half MMA 130 TFLOPS vs int8 250 TOPS (+7 ms MMA) + staging A16/B16 8.1 vs 3.8 ms |
| fp16 fold, table decode (DEC1, 12 KiB half grid tables, f16t) | 24.56 (**0.74×**) | table did not cut staging |
| fp16, device-half A xh (K=128, f16d128) | 23.79 (**0.77×**), rel_l2 6.6e-3 | only −0.4 ms for A16 |
| occupancy: K=64 staging passes, sm_b[128×64]=8 KiB + 1 KiB wsc (9.5 KiB, 1u decode) | 20.57 (**0.88×**), diff 0 (bit-exact) | no second TG/core gain; +2 barriers/block + less staging ILP |
| exact bit-cvt `as_type<float>(0x4B400000+x)-12582912` replacing `(float)cg` | 18.07 vs hot 17.79–18.24 (noise), diff 0 | `int→float cvt` is not the wall |
| 16-warp ≤64-reg, 2×16×32×32 `execution_simdgroup` per warp (128 rows/pass) | 27.04 (**0.67×**), diff 0 | MMA cost ∝ warps (16 vs 8) + regs |
| 16-warp, 1×16×32×32 per warp (64 rows/pass) | 25.52 (**0.72×**), diff 0 | same |
| q128 with `rint` float requant | 21.60 (**0.85×**), rel_l2 1.73e-2 | scalar cvt/rint requant ~9 ms |
| q128 int fixed requant (`c*R+0.5)>>16`) | 19.37 (**0.95×**) | ~7 ops/byte |
| q128 with 219 KiB constant uint2 requant table (107 ratios × 256 × 8B) | 24.90 (**0.74×**) | constant-cache thrash |
| q128 SWAR **Q8** requant (`_wv` in u16 lanes, 11 ops/word) | **17.30 (1.03× hot, 1.06× m2)** | LANDED |
| q128 SWAR + no-SWAR ablation (`R=0`, probe) | 16.25 (SWAR costs 0.57 ms) | requant is cheap; the rest is MMA/staging |
| q128 K=128, M=128 single tile (16 acc float4, 128 rows/pass) | 29.80, rel_l2 0.22 | 16-acc spill + wrong M=128-K128 layout probe; discarded |

K=128 `matmul2d` rate is linear in K (same 252 TOPS), so `q128`'s gain is purely apply ∝ 4× fewer
scale applies + one `op.run` per block; pair64+64 (128-row pass, 2 `M=64×K=128` ops) beats the
pair64+32 (96-row) walk by 0.2 ms (16.82 vs 17.06 in probe).

## 3. Landed lever (gated to the i8 prefill band)

`libr4d/r4d_ds41_ggml_i8.metal` (+1219): `constant ushort kRqR8[256]` (ratio table
`R = round(256*(2d_u+1)/(2d_max+1))`, 512 B), `gg_q128_swar` / `gg_q128_grp<T>` (SWAR Q8 requant of
the iq2 grid-u64/iQ3 grid words before the `kSign7P` sign XOR), `gg_q128_stage<T,BM>` (same 2 units
per thread as `gg_w_tile_s7_2u`, plus the cross-parity `d_max` via `simd_shuffle_xor 1` and skips
nothing; `sm_wsc[128]` holds one scale per output column per 128-K block),
`gg_q128_tile<T,BM>` / `gg_q128_pair<T,BM1>` (K=128 descriptor, one apply per block: `cvt + mul +
fma`, 4 or 8 groups), `GG_NAX_MOE_DEV_Q128_KERNEL`: >96 rows loop 128-row `pair<T,64>` chunks
(one staging pass per 128 rows), ≤96 rows use the m2-shaped q128 palette (`pair16/32`, `tile8/16/32/64`).
`libr4d/r4d_ds41_ggml_metal.mm` (+14, 1 changed): pipelines `g_pipe_moe_dev_q128[2]`
(`gg_nax_moe_dev_iq2_q128`/`_iq3_q128`), env `RADIANCE_MOE_Q128` (default on) selecting the q128
kernel only inside the existing i8 prefill band (`mt >= 0`, `T >= 16*ne`, `K % 256 == 0`, iq2/iq3)
— the band it wins; `RADIANCE_MOE_Q128=0` restores hot/m2.

## 4. Row bench old → new (real skew, `~/m137/bench137.mm`, gate real dist)

| shape / dist | m2 ms | hot ms | q128 ms | q128/m2 | q128/hot | rel_l2 vs hot |
|---|---:|---:|---:|---:|---:|---:|
| gate_up iq2, `real` | 18.36 | 17.86 | **17.30** | 1.061× | **1.032×** | 1.879e-2 |
| gate_up iq3, `real` | 20.31 | 19.49 | **19.17** | 1.059× | 1.017× | 1.479e-2 |
| down iq2, `real` | 8.98 | 8.79 | **8.53** | 1.053× | 1.030× | 1.880e-2 |
| down iq3, `real` | 9.83 | 9.55 | **9.28** | 1.059× | 1.029× | 1.479e-2 |

`real`: T=36 871 (gate) / 36 871 (down), 347 active experts, 55 hot, 43 zero; 0 non-finite on all
shapes. `diff` 146–169M/170M or 162–169M/189M outputs differ from hot (lossy requant, not a bug:
values move ≤0.5 code step on non-max-scale units).

## 5. Engine A/B at 22k (`:8020`, same binary, fresh serve per arm)

`~/m137/ab137.sh TAG [ENV]` (daily config + `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, doc
2337 then 22k 22 202 tok, max_tokens 4, greedy, thinking off; `:8000` daily untouched). Arms:
`RADIANCE_MOE_Q128=0` (a0, hot) vs `=1` (a1, q128). Both arms quiet (`qwatch max_requests_running
0.0`, 142 samples); `already held` 174.14 vs 173.84 GiB.

| chunk (6144 tok) | a0 moe ms | a1 moe ms | Δ |
|---|---:|---:|---:|
| 1 | 895.1 | 858.9 | −4.0 % |
| 2 | 869.7 | 845.7 | −2.8 % |
| 3 | 869.0 | 844.9 | −2.8 % |
| mean | **877.9** | **849.8** | **−3.2 %** (−28.1 ms) |
| tail chunk (3770 tok) | 778.2 | 755.7 | −2.9 % |

`prompt_ms` 22k 11 571.2 → 11 537.6 ms (−33.6 ms, −0.29 %); doc 1804.7 → 1789.5 ms; greedy content
md5 differs (lossy: 22k `1b7949ed` → `50e8986e`, doc `4f812a28` → `670fdf82`), 4 tokens each.

## 6. Kbench / exactness (`~/m137/kb137b.sh`, build 18:07)

rows_ggml 22/22 (1.824e-6), rec78 40/40 (4.418e-5), rec91c_attn_m3 56/56 (1.635e-4, 4 vacuous),
rec91c_attn 144/144 (4.236e-4, 4 vacuous), rec74 29/30 + `--op index` 10/10 (pre-existing
`mhc_mix hc=8` exact fail, same with `RADIANCE_MOE_Q128=0`), **rec93b_prefill 16/16 worst rel_l2
1.886e-2** (was 7.390e-3), **rec97_nax_i8 4/4 1.886e-2** (was 7.390e-3), rec113_dec256 8/8
(1.652e-5), rec116_slots 8/8 (7.785e-5). The two prefill fixtures do hit the i8 MoE band and move
under its 3e-2 tolerance; the lossy re-baseline is this 7.39e-3 → 1.886e-2.

## 7. Skipped / risks / next

- **Skipped:** 4-simdgroup half `matmul2d` full-use rate (the only untested fp16 hope: if 4 sg is
  1.7× the 8 sg rate, half MMA could match int8 and the fp16 fold would win big); M=128 single-tile
  q128 (layout probe + 16-acc spilling); `band7` row bench (engine arms cover); quiet battery
  content hashes (profile A/B rows only, as 131/134).
- **Risk:** lossy change moves every output (rel_l2 ~1.9e-2), changes greedy tokens, and leaves
  rec93b/rec97 at 1.886e-2 of the 3e-2 kbench tolerance (margin 37 %). `RADIANCE_MOE_Q128=0` is the
  one-switch rollback. Gate condition is the existing i8 band only; decode (`T < 16*ne`) untouched.
- **Lessons for probes (see MEMORY):** full-use cooperative-tensor destination micros; `cg[i]`
  reads of one element let the compiler DCE `matmul2d` (apply/MMA shares from partial-destination
  ablations are inflated); raw `thread` storage `&cg[z]` is identity order (verified); K=128 int8
  descriptor rate is linear in K (same 252 TOPS); 219 KiB constant tables thrash (keep ≤12 KiB).
- **Files:** `libr4d/r4d_ds41_ggml_i8.metal` (+1219), `libr4d/r4d_ds41_ggml_metal.mm` (+14, 1
  changed). Evidence host `~/.hermes/cache/scratch/m137/` (`bench137.mm`, `probe137.metal`,
  `tables137.metal`, `tables_rq8.metal`, `row_all.log`, `kb137b.sh`, `kb137.log`, `ab137.sh`,
  `ab137_both.log`, `prof137_a0.log`/`prof137_a1.log` on Mac `~/m137/`).
- Mac state left: shared tree `~/ai/src/radiance-mac` synced with the branch and built
  (`libr4d.so` 18:07); `:8020` dead; `:8000` daily untouched (pid 48914); no broad pkill.
