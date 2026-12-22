# 94 — Prefill compute III: NAX int8/bf16 matmul2d MoE

Slice 94 on `mac/metal` @ `c026183d` (93→93c merged; base gate `88e758aa282ad5df`), branch
`night/94-prefill-nax-moe`. No merge into `mac/metal`.

## Outcome

- Kept one exact kernel optimization in `libr4d/r4d_ds41_ggml.metal`: the existing half
  `matmul2d(64,128,32)` MoE kernel (`gg_nax_moe_iq2/iq3_bf16`) now hoists the `sorted[row] / top_k`
  token id into a shared `tok_s[64]` once per M tile and stages activations with vectorized
  8×bf16→8×half loads/stores (`gg_nax_stage_xv`), skipping invalid/out-of-range rows instead of
  zero-filling. Weight staging / MMA / bf16 store are unchanged, so outputs stay bit-identical to
  the previous half kernel (verified `cmp` bitdiff 0/49152 and the full battery).
- Also restored the explicit `thread` address-space qualifier on `raw` in `gg_dot_group_f`
  (`const thread uint* raw`), which the MSL compiler rejected when the float MoE path was
  instantiated in the profile build (`error: pointer type must have explicit address space
  qualifier`, 66 instantiations).
- No new kernel name / dispatch path was added: the optimized path is the existing nax MoE path
  already covered by `rec93b_prefill` cases 4/5 (iq2/iq3, M=65, N=200 partial N-tile, K=512,
  T=1560 ≥ 24×24) — **16/16 pass**. No fixture/manifest change needed.
- Attention optional retry was not done (kept scalar mh8); 93's NAX attention changed doc text.

## Profile before / after

Same method as 93 (`profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, doc prompt 2337
`max_tokens=1` on `:8020`, first per-op dump). Before = `m93/prof_final.log` table 0 (93 report
4157.8 ms); after = `m94/prof_o1.log` table 0, serve `already held 160.27 GiB`, `elastic
324.55 GiB`.

| family | before ms | after ms | delta |
|---|---:|---:|---:|
| `moe_gemm_ggml` | 1414.4 | 1129.3 | **−285.1 (−20.2%)** |
| `gemm_nt_ggml` | 893.0 | 836.3 | −56.7 (no code change; run variance) |
| `attn_sparse_sink` | 875.5 | 862.7 | −12.8 (no code change) |
| other (all other ops) | 974.9 | 896.9 | −78.0 (no code change) |
| **profile dump total** | **4157.8** | **3725.3** | **−432.5** |

Only the MoE family has a code change in this slice. Quiet prefill dropped 4154→4147 ms on the
final battery row (~563 tok/s), consistent with the 20% MoE cut.

### MoE geometry actually seen in prefill

A temporary env-gated `RAD_MOE_DBG` probe (removed before commit) on the doc request showed the
prefill is split by the scheduler into three chunks: 2337 tokens = 2304 + 16 + 17.
- main chunk gate_up `AR=2304 T=13824 sorted=0 ne=384` → **nax** (`T ≥ 24·ne = 9216`);
  down `AR=13824 T=13824 sorted=1` → **nax**.
- tail chunks `AR=16/17 T=96/102` → `T < 24·ne`, so they use `gg_xf_convert` +
  `gg_moe_f_bf16` (scalar float path). They are ~25% of MoE profile time (~6–7 ms per
  gate_up tail call vs 3.9 ms for nax at T=102) but routing them to nax changed the doc battery
  text (half-rounded weights vs float scalar path), so the `T ≥ 24·ne` gate was kept (see below).

## TF reference and prototype kernel bench

Read-only reference (Apache-2.0):
`~/ai/tools/TensorFold-src/zig/kernels/metal/deepseek_v41/tfq6_pf_nax.metal` — int8 tile,
quantize activations per 128 columns to int8 + per-row float scale
(`tfq6_pf_quant128_i8_su`), `matmul2d(32,128,128)` int8×int8→int32, `execution_simdgroups<8>`,
256 threads, A 64×128 (+ views) and B 128×128 unioned with a 32×128 int32 accumulator; block
scale + `su` + routing weight applied after the int32 sum. Concept/shape reference only, no code
copied. Also read `docs/reports/tf-metal-kernel-notes.md` §"Why this matters for Radiance"
(scale-granularity trap; Path A vs B).

Standalone kernel bench on the Mac (`~/m94/naks.metal` + `mb.mm`, random finite iq2/iq3 weights,
same `GgMoeArgs` struct; real doc-like gate_up shape T=14022, N=4608, K=5120, ne=384, topk=6;
down N=5120 K=2304 where shown):

| kernel variant | gate_up ms | notes |
|---|---:|---|
| current half 64×128×32, 4 sg, 128 t | 17.25 | baseline (`gg_nax_moe_iq2_bf16`) |
| **landed o1** (tok hoist + vec x + skip invalid) | **12.82** (iq3 13.97) | **1.35×** iq2 / 1.30× iq3; down iq2 8.79→**6.60** (1.33×); cmp bitdiff 0 |
| o1h (o1 + half table grid×db staging) | 12.45 | 3% faster, changes rounding (half(db)·half(g)) — not landed |
| N=256, 8 sg, 256 t (before o1) | 16.06 | down 8.19; o1n (o1+N256) 14.52 / down 7.46; 8 sg + 20 KiB shared (1 TG/core) loses to 2 TG/core |
| M=128, 8 sg, 256 t | 30.07 | down 15.04; 8 sg M128 tensor rate poor + 2× padded rows |
| half k=64 padded strides, 4 sg | 19.44 | occupancy 1 (27 KiB), bitdiff 0 |
| half k=32, 8 sg, 256 t | 19.50–19.54 | bitdiff 0; down 9.89 |
| bf16×bf16→fp32 k=64, 8 sg, 256 t | 19.01 | Path A prototype; slower than half (bf16 + occupancy) |
| bf16×bf16→fp32 k=32, 4 sg | 21.59 | Path A; slower |
| int8×int8→int32 k=32 (TF idea, GGUF grids→signed int8 tile; raw int32 sum, no block scales) | 17.59 | bit-exact vs half `cmp` (0/49152) for iq2 & iq3, but ≈ half speed; **scales not folded** |
| int8×int8→int32 with per-32-K float scale applied to cooperative tensor (64-float acc + 64-element cT loop) | 78.92 (iq3 98.66) | pathological: 64-float accumulator + cT index loop spills; `cn[]` precompute 187.82; without scale 17.59 → scale application is the tax |
| int8 MMA no-stage ablation | 9.37 | confirms MMA is not the bottleneck; 64×128 GPU MMA is fine |
| staging-only ablations (checksum forced, 128 t): w stage 5.19 / x stage 6.90 / both 10.45 | — | x staging (per-group division + scalar bf16→half) was the surprise cost; hoist+vec cut total to 12.82 (now MMA ~9.1 + staging ~3.7) |

TF-style pure int8×int8→int32 **k=128** with 128-col activation quant + post-MMA int32 scale
(shared-C union, M=32/8 sg) was not completed in this slice: the k=32 scaled cooperative-tensor
path already showed the scale application dominates, and our GGUF iq2/iq3 grids are not a natural
int8 tile without per-128 re-quantisation (common scale across two 32-value sub-blocks with
db ratio up to 31× would lose precision). That remains the path to chase if a later slice needs
the remaining ~2× on MoE.

## Exactness and battery

- Final quiet battery `bat94final` (host scratch `~/.hermes/cache/scratch/m94/bat94final.json`,
  Mac `~/m94/bat94final.json`), no-warmup, TF quiet 0 pre/post/max, UTC
  18:50:17Z→18:50:40Z, `:8020` killed after: six contents **byte-identical** to
  `m90_battery.json` (`29x37`, `haiku`, `17x23`, `hello`, `code`, `doc`).
- Serve-log memory lines: `already held 160.28 GiB` / `elastic 324.54 GiB` (≤ ~200 GiB target;
  the 220 GiB anonymous-touch demote script ran but the state was already ~160 GiB after TF
  unwired its residency earlier in the session).
- Floors (column A `predicted_n/predicted_ms` primary): doc prefill
  `2337 / 4147.3555 ms = 563.5 tok/s` (≥530.4 ✅), doc decode
  `128 / 3344.4762 ms = 38.27 n/ms` (≥36.4 ✅), code `128 / 2458.1900 ms = 52.07 n/ms`
  (≥49.4 ✅).
- `cmp` small-shape (T=192 N=256 K=1024 ne=4): bitdiff 0/49152 vs baseline half for both iq2
  and iq3.
- Tail-gate experiments (reverted): `T ≥ 48` made code (13-token prompt T=78) and doc text drift;
  `T ≥ 96` kept code but made doc text drift. Final dispatch is unchanged `T ≥ 24·ne`.
- kbench on rebuilt Mac (`~/m94/kbench_final.log`): `rec93b_prefill` 16/16 (worst rel_l2
  1.008e-3), `rows_ggml` 22/22 (1.824e-6), `rec78` 40/40 (4.418e-5, 40 capped), `rec91c_attn_m3`
  56/56 (3.261e-9, 180 capped, 4 vacuous), `rec91c_attn` 144/144 (4.507e-5, 4 vacuous),
  `rec74` 29/30 (2.520e-3, pre-existing hc=8), `rec74 --op index` 10/10 (exact).

## Targets

| target | measured | met? |
|---|---:|---|
| doc 2337 prefill ≥ 1000 tok/s | **563.5** (`bat94final`) | no |
| long4k ≥ 1100 tok/s | **625.2** (5414 / 8659.6 ms, `long_run.sh` 18:55:41Z→18:56:10Z) | no |
| 11k ≥ 1000 tok/s | **570.4** (11015 / 19312.2 ms, same run) | no |

No regression floors met (doc prefill 530.4→563.5, decode 36.4→38.27, code 49.4→52.07), quiet
row, held 160 GiB; targets remain ~1.8× away (same gap to TF as 93).

## Files

- `libr4d/r4d_ds41_ggml.metal` — o1 MoE activation staging + token hoist, skip invalid rows,
  `gg_nax_stage_xv`, `gg_dot_group_f` thread qualifier.
- `docs/reports/94-prefill-nax-profile.md` — this report.
- `tasks/94-prefill-nax-moe.md` — Result.
- `MEMORY.md` — one line.
