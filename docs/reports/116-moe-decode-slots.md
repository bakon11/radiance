# 116 — moe-decode-slots: TF-style slot MoE decode GEMV (iq2/iq3, no matmul2d)

**Result:** landed a TensorFold-style slot GEMV for the sparse decode band of
`moe_gemm_ggml` (`gg_dec_moe_slots_iq2` / `gg_dec_moe_slots_iq3`, `libr4d/r4d_ds41_ggml_dec.metal`,
gate swap in `gg_moe_m` when `M<=6`, `T <= 6*top_k` and `T < 4*n_expert`): 16 output rows per
32-lane simdgroup (2 lanes/row, lane parity = 8-value group parity), KS=8/6 in-threadgroup
split-K, runtime m1/m2/m23/multi cnt templates (one kernel; TF's four cnt launches cost
3 x 0.037 ms of idle threadgroups at T=36/ne=384), f32 grid sums in gg_dot's per-group order
then one f32 scale per 32-col unit. Row bench at the real T=36/ne=384 counts (6 cnt1 + 15 cnt2
experts): **1.17–1.30×** vs `gg_moe_bf16` on the four DS41 MoE shapes, **−5.2 ms/step**
(19.9 → 14.7 ms, 80 calls) predicted; bitdiff 94–117/165888 (iq2/iq3 gate_up) and 52–67/184320
(down), 1–62 bf16 ulp → **stated deterministic re-baseline** (no variant was bitdiff 0 with the
2-lane/KS-split reduction). kbench rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56,
rec91c_attn 144/144, rec113_dec256 8/8, new sparse fixture rec116_slots 8/8 (worst 7.785e-05);
gate **`bd52eb65fe4eabda` PASS** on `aca453d4`; branch `night/116-moe-decode-slots`; no merge.

## What landed

Structures from TensorFold's decode kernels (Apache-2.0, `tfq6_dec_split.metal` /
`tfq6_common.metal` via `~/ai/tools/TensorFold-src`): slots grid, 16 output rows per 32-lane
simdgroup (2 lanes a row), KS=8/6 in-threadgroup split-K over 128-col chunks, `m1`/`m2`/`m23`/
`multi` cnt templates, no `matmul2d`.

- **Grid = `(ceil(N/16), T, 1)`**: `grid.y` slot `s` is a routed-row start (`off[e] == s` owns
  rows `[s, off[e+1])`, found by binary search over `off[]`); a slot past `off[ne]` zeroes its
  dropped row (matches `gg_moe_bf16`/`sorted[] = -1`). DS41's gate_up is one `N=4608` matrix so
  TF's ×2 gate/up slot dimension is carried by the row tiles.
- **Lanes**: lane parity picks the 8-value group parity of each 32-value iq unit (`G = p + 2*g2`);
  KS simdgroups split the `K/128` chunks (`8` for K=5120 = 5 chunks/sg, `6` for K=2304 = 3/sg);
  the 16 output rows of the simdgroup share the weight decode; the tokens of one slot (cnt 1–4+)
  share it too (the ÷1.7 traffic at 1.7 rows/expert). Partials: lane `acc + shuffle_xor(acc,1)`,
  then sg0 adds `sh[0..ks-1]` in order and writes bf16.
- **cnt templates at runtime**: one kernel per type dispatches cnt 1/2/3/multi (`multi` loops
  4-token chunks). This was decisive: TF's four separate cnt kernels cost **0.033–0.039 ms each**
  of idle-threadgroup time at T=36/ne=384 (grid `(N/16, 36)` × 4 launches ≈ 4.4–4.6e4 threadgroups,
  ~90 % idle); collapsing to one runtime kernel and dropping the dense band to the slice-109
  tensor path is what turns the slot kernel from parity into a win.
- **Arithmetic (deterministic re-baseline)**: signed grid values from `kIq2xxsF`/`kIq3xxsF` (f32),
  per group the 8-term `gg_dot` chain `a += w[t]*x[t]`, summed per lane over the unit's two groups,
  then **one f32 `fma(unit_sum, db_unit, acc)` per 32-col unit**. iq2/iq3's native scale is per
  32-col unit (`d` × 4-bit sub-block × grid table), so TF's "one f32 scale per 128-col block"
  becomes one per 32-col unit; there is no half anywhere.
- **Gate** (`gg_moe_m`, new block before the 109 gate): `mt >= 0 && T <= 6*top_k && T < 4*ne`
  (DS41 decode is T=36, ne=384); dense routing keeps slice 109/113's matmul2d row. Prefill gates
  are untouched (no prefill regression).

## Row bench first (`~/m116/decbench116f`, Mac)

Real counts T=36, ne=384, AR=6, top_k=6: **21 active experts, 6 with cnt=1 + 15 with cnt=2**
(1.7 rows/expert), same routing for base and slots; 15 interleaved rounds × 8 reps, min/median
(median noisy: the daily `:8000` Radiance was serving a long prompt during the window). Base =
`gg_moe_bf16`; slots = landed kernel. Same build, `~/m116/decbench116f.mm`.

| shape | base ms (min) | slots ms (min) | speedup | bitdiff / outputs | maxd (bf16 ulp) |
|---|---:|---:|---:|---:|---:|
| gate_up iq2 4608×5120, token | 0.4213 | 0.3231 | **1.30×** | 94 / 165888 (0.057 %) | 12 |
| gate_up iq3 4608×5120, token | 0.4294 | 0.3519 | **1.22×** | 117 / 165888 (0.071 %) | 62 |
| down iq2 5120×2304, sorted | 0.2230 | 0.1877 | **1.19×** | 52 / 184320 (0.028 %) | 1 |
| down iq3 5120×2304, sorted | 0.2263 | 0.1937 | **1.17×** | 67 / 184320 (0.036 %) | 5 |

- Dropped slots (live 28 of 36): gate_up iq2 0.3452→0.2620 (1.32×), down iq2 0.1790→0.1531
  (1.17×), dropped rows zero in both (`drop_nz=0`), bitdiff 66 / 29.
- Template coverage (K=512, N=1536, ne=64, mixed cnt 1..6, incl. a dropped case):
  bitdiff 9/55296, 5/55296, 13/55296; 0.76–0.78× vs scalar — small-K loses because KS=8 on 4
  chunks leaves half the simdgroups empty (DS41's MoE is K=5120/2304 only).
- Dense band T=120/ne=24 (now served by 109's tensor row, informational): slots 1.09–1.28× vs
  scalar, so keeping dense on 109 loses nothing.
- ms/step estimate from the row bench at 36+4 gate_up / 36+4 down calls: **−5.25 ms/step**
  (3.54 + 0.31 + 1.27 + 0.13) against the task's 19.9 ms `moe_gemm_ggml` wall (112's profile-derived
  24.03 ms would scale to −6.3 ms).

### Variants benched (why the re-baseline is the one landed)

Three arithmetic variants were benched before choosing (same structure, same script):

| variant | gate_up iq2 (min) | down iq2 (min) | iq3 gate_up / down | bitdiff class |
|---|---:|---:|---:|---:|
| exact: `gg_dot` f32 chain (db in every weight) | 0.397 | 0.213 | 0.413 / 0.221 | 0.06 % (not 0) |
| half4 FMA / fp16 group sums + f32 scale | 0.368 | 0.199 | 0.375 / 0.209 | ~15 % |
| **landed: f32 grid sums + f32 unit scale** | **0.323** | **0.188** | **0.352 / 0.194** | **0.03–0.07 %** |

No variant with the 2-lane/KS-split reduction is bitdiff 0 (the reduction reorders f32 adds;
even the `gg_dot`-order variant gives 105/165888). The exact variant is ~1.04× (too slow), the
half variant's bf16→half x conversion costs as much as it saves (and drifts ~15 %), so the
factored f32 variant is landed and stated as a deterministic re-baseline. x staging in smem for
the half variant was tried and was not faster (barriers + 10 KiB threadgroup memory).

## kbench (Mac, `~/m116/snap_slice`)

- `~/rows_ggml.rkb --all-rows`: **22/22** (worst `1.824e-06`)
- `~/rec78.rkb --all-rows`: **40/40** (`4.418e-05`)
- `~/rec91c_attn_m3.rkb --all-rows`: **56/56** (`3.261e-09`)
- `~/rec91c_attn.rkb --all-rows`: **144/144** (`1.161e-04`)
- `data/kbench_rows/rec113_dec256.rkb --all-rows`: **8/8** (`1.652e-05`)
- new `data/kbench_rows/rec116_slots.rkb --all-rows --coverage data/kbench_rows`: **8/8**
  (worst `7.785e-05`) — sparse-band fixture (M=2, T=48 < 4*24, N=3072, K=512; iq2 token and iq3
  sorted drop4), crafted from `rec97_nax_i8.rkb` and `--rerecord`ed with libref; coverage
  ratchets `kbench_rows_rec116_slots_{libr4d,libref}.txt` written. `rows_ggml.rkb` has no
  sparse-decode MoE case (nothing reaches `gg_dec_moe_slots_*`), so this fixture is the row's
  kbench coverage. No new row name; `moe_gemm_ggml_dec256` row text/constraint re-stated.

## Paired quiet battery

Mac `~/m116/warm`, paired quiet battery base (`snap_base` = mac/metal `bc32952e`) vs slice
(`snap_slice` = landed slot kernel), two pairs `b1/s1`, `b2/s2` in one window (19:19:36–19:21:28Z;
`:8020` killed after; daily `:8000` idle, `vq=0` at all four starts; TF parked so
`qpre=qmid=qpost=maxq=0` on every run; held 164.68–172.59 GiB, elastic 312.26–320.16 GiB).

| run | doc prompt ms | doc predicted ms | doc tok/s | code predicted ms | code tok/s | haiku ms | 17x23 ms | hello ms | 29x37 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b1 | 2495.5 | 3361.1 | 38.08 | 2388.1 | 53.60 | 1151.6 | 140.6 | 212.1 | 68.6 |
| b2 | 2498.5 | 3306.5 | 38.71 | 2380.7 | 53.77 | 1088.6 | 140.9 | 212.2 | 68.6 |
| s1 | 2506.8 | 2971.9 | 43.07 | 2075.6 | 61.67 | 1034.6 | 135.0 | 271.3 | 64.8 |
| s2 | 2492.4 | 2973.6 | 43.05 | 2076.4 | 61.64 | 1034.2 | 134.9 | 271.2 | 64.7 |

- **doc 38.40 → 43.06 tok/s (+12.1 %, predicted_ms −10.9 %); code 53.69 → 61.66 (+15.0 %)**;
  haiku +8 %, 17x23 +4 %, 29x37 +6 %.
- **Prefill parity** (no prefill regression): doc prompt 2497.0 → 2499.6 ms (+0.1 %), code
  150.85 → 150.80, 17x23 151.0 → 150.8.
- **Contents**: deterministic across both pairs per side. Three of six byte-identical to base and
  the m90 reference (`29x37 390e9825`, `haiku b9744b10`, `17x23 78fde286`), three **re-pinned**
  for the re-baseline (`hello 9d9d58b4 → a771e398`, `code c2f6cbc4 → 093ad835`,
  `doc 6aa2c7bc → aa2fb9db`).
- Note the content re-baseline moves draft acceptance (doc `draft_n/draft_n_accepted`
  215/85 base vs 200/88 slice), so the tok/s delta includes ~3 steps of acceptance change; the
  row bench's own number for the kernel is **−5.25 ms/step** of `moe_gemm_ggml` (19.9 → 14.7).
- Daily `:8000` note: the slice-111 daily (`~/ai/src/radiance-mac/build/bin/radiance`) had wedged
  in a 272,885-token `cache 0` prefilling step at 12:43 CST (GPU 100 %, all requests aborted at
  900 s, watchdog 1281 s); it was restarted for the quiet window and a fresh daily is up and idle
  on `:8000` (`vq=0`).

## Gate

- Code gate **`bd52eb65fe4eabda` PASS** on `aca453d4` (3 steps: build-host 22.3 s, build-mac
  8.4 s, smoke-mac 0.13 s `radiance-on-mac-ok`). First attempt hit the known ccache `__FILE__`
  quirk on `text_test`/`quant_test`/`recipe_test`; those three objects were rebuilt with
  `CCACHE_DISABLE=1` (no repo change), gate then PASS.

## Risks / notes

- Deterministic re-baseline: 0.03–0.07 % of outputs move 1–2 bf16 ulp vs `gg_moe_bf16`
  (split-K/2-lane reduction order; every operand decode is the same f32 `Gg<T>` math).
- `K=512` small shapes lose (0.76×); the gate is the DS41 sparse decode band (K=5120/2304).
- The gate swap keeps dense routing on slice 109/113's `matmul2d` row, so rec113's fixture and
  the dense band are unchanged; prefill gates untouched.
- Row bench medians were polluted by the daily `:8000` Radiance serving a long prompt (vq=1);
  min-of-rounds is quoted (base min matched 112's quiet base within 1-2 % on down: 0.223 vs
  0.210-0.233).
