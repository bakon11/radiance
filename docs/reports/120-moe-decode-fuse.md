# 120 — moe-decode-fuse: `gu_reduce` (gated gate_up slot GEMV) + `down_reduce_combpost`

**Result:** landed the gate_up slot GEMV with the clamped SwiGLU as its epilogue
(`gg_dec_moe_gated_iq2/iq3`, `moe_gemm_ggml_gated` op, `libr4d/r4d_ds41_ggml_dec.metal`), issued
in place of `moe_gemm_ggml` (gate_up) + `swiglu_clamped` on the 116 sparse decode band: **bit-exact**
(0/82944 outputs differ, row bench; six battery contents byte-identical to base, draft_n/accepted
200/88 on both sides), row bench iq2 **0.3180 → 0.2889 ms (1.10×)** and iq3 **0.3443 → 0.3154 ms
(1.09×)** at T=36/ne=384 = **−1.2 ms/step predicted** (40 trunk gate_up calls), paired quiet
battery **−0.21 ms/step measured** (doc 2959.3 → 2950.0 ms predicted, −0.32 %, −9.4 ms over 44
steps; code −0.24 %): the separate `swiglu_clamped` launch was already overlapped in the queue, so
only the kernel's own delta lands. `down_reduce_combpost` (`gg_dec_down_combpost` +
`moe_gather_combpost` row/schema) is landed and bit-exact (0/122880 out, 0/30720 y) but **benched
0.66× and dropped / not wired**: one threadgroup a row leaves 6 threadgroups, which cannot hide
the gather's memory latency that `moe_gather`'s 480-threadgroup grid hides. kbench rows_ggml 22/22,
rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144, rec113_dec256 8/8, rec116_slots 8/8 (worst
7.785e-05, same as the 116 floors); gate **`bc64cb96af46bae4` PASS** on `8c1f86e0` (report, Result + MEMORY commit cited below); no merge.

## What landed

TF's `gu_reduce` is *reduce + SwiGLU × route + bf16 round + down prep*. After 116 the reduce is
already in-threadgroup in the slot GEMV (`gg_slot_emit`: lane xor + `sh[ks][16]` + one bf16 store),
and DS41's GGUF-block experts are unrotated (`expert_rot == 0` on the ggml arm), so the fusion is
the rest of the list:

- **`gg_dec_moe_gated_iq2/iq3`** — the same slot kernel (16 output rows per 32-lane simdgroup, 2
  lanes a row, KS=8/6 in-TG split-K, runtime m1/m2/m23/multi cnt templates) with the grid halved
  to `ceil(N/2/16)`: each threadgroup dots 16 gate rows (`nrow`) and the 16 up rows (`nrow + N/2`)
  of its slot, rounds **both** to bf16 exactly as the two-kernel chain's stores do
  (`gg_bf2f(gg_bf16(v))`), then applies `swiglu_clamped`'s formula
  `(min(g, limit) / (1 + precise::exp(-min(g, limit)))) * clamp(u, -limit, limit)` and stores the
  bf16 product straight into the down GEMM's input (`w.eff.x`, half width).
- **Arch gate** (`rad_block_moe_q.h`, gg arm of `MoeQ::declare`): `moe_gemm_ggml_gated` is declared
  (optional, `rad_op_declared` + row constraint) when the gg arm is exactly `gu == 2`, unrotated
  bf16 GGUF-block experts, `c.swiglu_limit > 0`, no `swiglu_step`/`swiglu_alpha`/situ caps, no
  gate_up bias and `gact == "silu"`; its M range is **1..6** (the row's band). `pass()` issues it
  when `rows <= 6 && rows * k < 4 * ne` (the 116 band: `T <= 6*top_k && T < 4*n_expert`) and skips
  `gq_exp.step` (the `swiglu_clamped` launch); every other band keeps `op_gu` + `gq_exp`, both of
  which stay declared. That drops 40 launches a step (1,334 → ~1,294) and the `[36, 4608]` egu
  write/read round trip.
- **Row/op plumbing**: row `moe_gemm_ggml_gated_dec256` (Metal only, `r4d_ds41_ggml.inc`), op
  schema `moe_gemm_ggml_gated` (`abi/rad_op_schemas.h`, 5 operands as `moe_gemm_ggml`, `limit`
  param), `r4d_shape_moe_gemm_ggml_gated`, launcher `r4d_rad_moe_gemm_ggml_gated` in
  `r4d_ds41_ggml_metal.mm` (`gg_moe_m(a, s, gated)`), pipes `g_pipe_gated[2]`.
- **Route weight** stays in `moe_gather` (f32, as now): folding it into the gated product (TF's
  `× route weight`) would move bits and save no launch, so the fusion is bit-exact instead.
  Recorded as the one deviation from TF's list.
- **`down_reduce_combpost`** (`gg_dec_down_combpost`): `moe_gather_inv`'s ascending-slot f32 sum +
  shared fold, then `mhc_post` + `mhc_collapse` + `rmsnorm` (the next layer's `pcn_a`), one
  threadgroup a row, `-ffp-contract=off` (the chain's kernels are); op `moe_gather_combpost`
  (`abi/rad_op_schemas.h`), row `moe_gather_combpost_bf16`, shape `r4d_shape_moe_gather_combpost`,
  launcher `r4d_rad_moe_gather_combpost`. **Not wired** (see below).

## Row bench first (`~/m120/decbench120`, Mac, `~/m120/decbench120.mm`)

Real counts T=36, ne=384, AR=6, top_k=6: 21 active experts, 6 cnt=1 + 15 cnt=2 (same routing as
116); random iq2/iq3 blocks (`fill_iq`), random bf16 activations in [-3, 3], limit 10; 8 reps × 13
rounds, min of rounds; sources loaded from the slice tree's `libr4d/*.metal`.

| fusion | shape | base (min ms) | fused (min ms) | speedup | bitdiff |
|---|---|---:|---:|---:|---:|
| gu (iq2) | gate_up 4608×5120, T=36 | slot 0.2954 + swiglu 0.0226 = **0.3180** | **0.2889** | **1.10×** | **0/82944** |
| gu (iq3) | gate_up 4608×5120, T=36 | slot 0.3233 + swiglu 0.0210 = **0.3443** | **0.3154** | **1.09×** | **0/82944** |
| combpost | down 5120×2304 T=6, n=5120, hc=4 | gather 0.0204 + pcn 0.0312 = **0.0516** | **0.0781** | **0.66×** (drops) | **0/122880** out, **0/30720** y |

- gu: −0.029 ms a gate_up call × 40 trunk layers = **−1.16 ms/step** predicted; the byte-exact
  check holds at the row level for both iq2 and iq3 (every gate/up value is rounded to bf16 before
  the activation, so the product equals `swiglu_clamped`'s down to the last bit; `precise::exp`,
  `clamp` and the multiply order are copied).
- combpost: bit-exact, but **slower**. `moe_gather_inv` runs one thread per output element (T·n =
  30,720 threads, 480 threadgroups) while the fused kernel is one threadgroup a row (6), so the
  gather's `ye`/`inv`/`ew`/`sh` loads lose all latency hiding; the pre-existing `pcn_a` kernel was
  already only 6 threadgroups, and adding the gather to each thread made it 2.5× the pcn alone.
  **Recorded + dropped (not wired)**; a split-row form (partial sums + a merge) would be the next
  attempt. The kernel, row and schema stay in the tree behind the unused op name.
- Deviation noted: the 29 µs saved per call in the isolated bench is 0.21 ms/step in the real
  step (see battery), i.e. the `swiglu_clamped` launch was already overlapped: only the kernel's
  own delta lands at step scale.

## Paired quiet battery (`~/m120/warm`)

Mac, paired quiet battery base (`snap_base` = `mac/metal` `52049b15` build) vs slice
(`snap_slice` = this branch), two pairs `b1/s1`, `b2/s2` in one window (21:34–21:36Z); `:8020`
killed after; the daily `:8000` Radiance was idle (`vllm:num_requests_running` 0 at all four
endpoints), TF parked (`qpre=qmid=qpost=maxq=0` on every run); held 182.59 GiB, elastic 302.26 GiB;
per-snapshot `radiance_home` (the shared `~/ai/src/radiance-mac` tree is written by other slices'
gates).

| run | doc tok/s | doc pred ms | code tok/s | code pred ms | haiku ms | 17x23 ms | hello ms | 29x37 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| b1 | 42.34 | 3023.4 | 60.00 | 2133.2 | 1070.3 | 137.7 | 276.5 | 64.7 |
| b2 | 43.25 | 2959.3 | 61.86 | 2069.1 | 1030.3 | 134.1 | 270.1 | 64.5 |
| s1 | 43.39 | 2949.8 | 62.00 | 2064.5 | 1030.2 | 134.1 | 270.1 | 9.9\* |
| s2 | 43.39 | 2950.0 | 62.01 | 2064.2 | 1030.9 | 134.3 | 270.2 | 9.9\* |

\* 29x37 is 3 tokens; both slice rows had a cold-weights prompt (2410/335 ms vs base 3746/274 ms)
— its 9.9 ms is not comparable across rows.

- **doc 43.25 → 43.39 tok/s (+0.3 %; predicted_ms −0.32 %, −9.4 ms)**, code 61.86 → 62.00 (+0.2 %),
  haiku/17x23/hello flat (±0.1 ms). The base pair spread is 2.2 % (b1 was a cold row: prompt
  3420 ms), the slice pair spread is 0.2 ms — the effect is small but reproducible across the two
  slice rows.
- **Contents byte-identical to base on all six** (`390e9825`, `b9744b10`, `78fde286`, `a771e398`,
  `093ad835`, `aa2fb9db`) and `draft_n`/`draft_n_accepted` 200/88 on both sides of `doc` → the
  fusion is bit-exact at the model level, **no re-pin**.
- **Prefill parity**: doc prompt 2528.5 → 2518.5/2536.5 ms (noise), code 150.4 → 150.5, haiku
  210.1 → 210.4, 17x23 150.5 → 156.4 (cold-row b1 154.7).
- Profile (`~/m112f/prof112.sh` on the slice): `moe_gemm_ggml_gated` 80 calls / 26.4 ms (2 passes ×
  40 trunk layers), `swiglu_clamped` down to the shared arm only.

## kbench (`~/m120/src_slice`, `rad-kbench --all-rows`)

- `~/rows_ggml.rkb`: **22/22** (worst `1.824e-06`)
- `~/rec78.rkb`: **40/40** (`4.418e-05`)
- `~/rec91c_attn_m3.rkb`: **56/56** (`3.261e-09`)
- `~/rec91c_attn.rkb`: **144/144** (`1.161e-04`)
- `data/kbench_rows/rec113_dec256.rkb`: **8/8** (`1.652e-05`)
- `data/kbench_rows/rec116_slots.rkb`: **8/8** (`7.785e-05`)

Identical to the 116 floors. No new fixture: the fixtures replay op names recorded from libref, and
`moe_gemm_ggml_gated` is an arch-declared op (like `moe_gemm_q_gated`) — no fixture issues it. No
new row name for the gather+post (`moe_gather_combpost` has a row but is not issued).

## Gate

- Code gate **`bc64cb96af46bae4` PASS** on `8c1f86e0` (3 steps: build-host 22.1 s,
  build-mac 58.2 s, smoke-mac 0.1 s). First invocation from the worktree failed
  in `build-host` because `bun cli.ts gate radiance-mac` defaults `--repo` to the main checkout
  (`/home/don/llms/models/research/radiance-mac`, whose `build-host/CMakeCache.txt` still names the
  pre-move path `/home/don/llms/research/radiance-mac`); `--repo "$PWD"` runs the gate on the
  worktree.

## Rebase

mac/metal advanced while this slice ran (117 indexer, 119 dense chains, 114 dflash row: `cafdb79e`).
The branch is rebased onto it (clean except a MEMORY.md append conflict); the gated kernel re-benched
on the rebased tree (iq2 0.3198 → 0.2883 ms, 1.11×, bitdiff 0/82944) and the gate re-run on the
rebased tip: **`a347ed5a8b3ec42d` PASS**. The paired battery above was measured against the dispatch
base `52049b15` (with its own `snap_base`/`snap_slice` builds); 119 moves the dense arm, not the
MoE, so the slice delta stands, but it is not a battery against `cafdb79e`.

## Files

- `libr4d/r4d_ds41_ggml_dec.metal` — `gg_swiglu`, `gg_slot_gated_emit`, `gg_slot_moe<T, G>`,
  `gg_dec_moe_gated_iq2/iq3`, `GgCpArgs`/`gg_cp_body`/`gg_dec_down_combpost` (`GgMoeArgs` gains
  `nn` + `limit`)
- `libr4d/r4d_ds41_ggml_metal.mm` — `g_pipe_gated[2]`, `g_pipe_cp`, `gg_moe_m(gated)`,
  `gg_gather_cp_m`, launchers
- `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_ds41_ggml.inc` — rows + constraints
- `libr4d/r4d_ds41_ggml_shapes.inc`, `kernelcommon/rad_gpu_shapes.h` — shape hooks
- `libr4d/r4d_plugin.h`, `libr4d/r4d_ds41_ggml.h` — declarations
- `abi/rad_op_schemas.h` — `moe_gemm_ggml_gated`, `moe_gather_combpost`
- `arch/common/rad_block_moe_q.h` — declare + issue the gated op, skip `gq_exp.step` in the band
- `docs/reports/120-moe-decode-fuse.md`, `tasks/120-moe-decode-fuse.md`, `MEMORY.md`

## Risks / notes

- Bit-exact by construction (bf16 round of gate and up before the activation; same clamp/exp/order):
  no content re-pin, no acceptance change.
- The arch gate is a runtime predicate (`rows <= 6 && rows * k < 4 * ne`) identical to the 116 band
  the slot kernel is gated on; wider passes keep `moe_gemm_ggml` + `swiglu_clamped`. Prefill and the
  shared arm are untouched.
- `down_reduce_combpost`: bit-exact but 0.66× at T=6 with one threadgroup a row; unwired. The
  `moe_gather_combpost` op name, row, schema and kernel are in the tree; no fixture or config uses
  it.
- Step-level gain is small (−0.32 % doc) against a predicted −1.2 ms/step: only the kernel delta
  lands, the removed launch was already overlapped. The bigger half of TF's MoE decode plan (the
  slot kernel itself) is 116's.
- Shared-tree note: the Mac's `~/ai/src/radiance-mac` is written by other slices' gates; this
  slice built and batted from its own `~/m120/src_{base,slice}` trees and per-snapshot
  `radiance_home`.
