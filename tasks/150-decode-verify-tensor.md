# 150 — decode: narrow-B tensor GEMM for the verify band (M=4)

**Status:** result · **Size:** M–L · **Base:** `mac/metal` @ `21e556af` (+ rebase before Mac turn) · **Branch:** `night/150-decode-verify-tensor`

## What

Daily decode runs spec ON with `draft-depth-lawless 3` → greedy verify is **M = 4** rows per
dense `gemm_nt_ggml` call (adaptive depth 5–6). RC1 step ~50.4 ms; `gemm_nt_ggml` (dense verify,
562 calls in 112) is ~12 % of it. The 131–137 wave landed a q8 simdgroup-MMA dense kernel that
won 1.34× **only at M=6** — the daily's M=4 band never fires it (mac-harness note: "check the
daily's real verify band before gating a decode kernel to a single M").

Research (rc2-roadmap): llama.cpp **#35281** — `kernel_mul_mm_tensor_q4_K_f32_4x16`, a dedicated
**narrow-B Metal 4 tensor GEMM for N=9..64** on `has_tensor` (M5 Neural Accelerator) devices —
exactly our band; #35657 (KS=64 + uint SWAR dequant, K side); mlx-serve #1605 wider dense
kernels. M5 has NAX tensor ops (BaseRT arxiv 2607.19438).

**Goal: cut the dense verify family (`gemm_nt_ggml` decode calls at M=2..6) ≥20 % (stretch ≥30 %)
→ step ≥5 % (stretch ≥8 %) by a narrow-B tensor-op GEMM for the verify band, keeping M=1/spec-OFF
decode and 22k prefill on the old path unless measured; byte-identical preferred.**

## How

1. Quiet `:8020` DECODE profile at tip (spec ON): the per-call `gemm_nt_ggml` shapes in one step
   (M values, N, K, calls), plus the same at M=1 (spec OFF). Name the real verify band (M=4 greedy;
   which M adaptive uses).
2. Committed row bench (`tools/bench150.mm`-style, real shapes, command in report): old q8 MMA vs
   a narrow-B tensor GEMM (Metal 4 `matmul2d`/tensor ops path as already used in the prefill i8
   kernels, or simdgroup_matrix on 4x16/8x8 tiles) at M = 1..6, N/K of the dense rows. Pick the
   one that wins; if the win is K-side (dequant/SWAR), same treatment.
3. Wire behind an env rollback knob (default on), gate on M (and N/K) so other bands keep the
   old kernel unless benched faster; bit-exact if possible (same fma order per output); if
   association drift, record 22k spec-OFF md5 and the short-answer content both arms.
4. kbench floors (`rows_ggml`, `rec78`, `rec91c_attn` 144/144, `m3` 56/56, `rec74 --op index`
   10/10, `rec93b`, `rec97`, `rec113`, `rec116`, `rec121`, `rec140`, `rec141`); new kernel owes a
   kbench fixture that runs it (worst rel_l2 quoted).
5. Quiet `:8020` step A/B + 22k regression check; report `docs/reports/150-decode-verify-tensor.md`,
   Result in this file, one MEMORY.md line, gate PASS on pushed tip, push
   `fork night/150-decode-verify-tensor`, **no merge**.

## Acceptance

- `gemm_nt_ggml` decode family −20 % at M=4 (stretch −30 %); step spec-ON improved ≥5 %; spec-OFF
  and 22k no regression >2 %; kbench floors; new fixture; determinism recorded; gate PASS.

## Stretch (not acceptance)

- Combined decode ≥70 tok/s on the next BetterBench quick.

## Harness

- **fact 2035: `:8000` daily DOWN while any `:8020` serves** (stop listener, down whole window,
  restart once at end from `~/ai/src/radiance-mac-daily`:
  `RADIANCE_BIN=$HOME/ai/src/radiance-mac-daily/build/bin/radiance bash scripts/mac/serve-mac-daily.sh 8000`,
  ~50 s, /v1/models + smoke `Reply with exactly: back online.`).
- Serve `:8020`: temp copy of `deploy/mac/mac-daily.yaml`, `sed -i '' -E
  's/^([[:space:]]*)port: [0-9]+/\1port: 8020/'`, `~/ai/src/radiance-mac/build/bin/radiance --config <tmp>`
  background, poll /v1/models ≤360 s, kill by PID. Profile: `profile-ops: true` + `RADIANCE_PROFILE_EVERY=1`.
- Shared tree `~/ai/src/radiance-mac`; `MAC_SRC=ai/src/radiance-mac bash scripts/mac/mac-build.sh`.
- kbench: `build/bin/rad-kbench --home build/radiance_home --fixture <rkb> --all-rows [--report]`.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo <worktree>`
  (`__FILE__` trap → `CCACHE_DISABLE=1` text/quant/recipe `.o`).
- **LEASE: poll `/home/don/.hermes/cache/scratch/mac_free_149` (60 s) before ANY Mac work; host
  work first; touch `mac_free_150` when completely done.** Rebase onto mac/metal if the tip moved
  before your Mac turn; abort on conflict, note it. `git push` alone, no `-f`.
- **DEADLINE 06:00 CST 2026-12-27 (hard): report + gate + push by 05:30 CST. If your Mac turn
  starts after 04:00, do the smallest complete lever; if the flag hasn't arrived by 04:30, note
  blocked, touch your flag, report.**
- Do NOT cite TensorFold. Commit early.

## Result (2026-12-27)

**MISS** (gate landed closed; default path unchanged). Rebased clean onto `mac/metal` `b91389ab`.
Landed Metal 4 `matmul2d` 8×32×32 narrow-B verify kernel `gg_nb_q{8,5,6}_bf16` (block-coalesced
unit staging, SG=4, 128 threads, chunk = one 256-K block), host gate after the M=6 q8 gate behind
**`RADIANCE_GG_NARROW=1`** (opt-in probe; default = old `gg_warr_m4` bit-identical), and committed
row bench `tools/bench150.mm`.
- **Row bench M=4 (M5 Ultra):** every dense row slower than old: o_b q6 0.0644→0.1259 (0.51×),
  o_b q5 0.0659→0.1278 (0.52×), down q6 0.0328→0.0431 (0.76×), down q8 0.0321→0.0514 (0.62×),
  gate_up q8 0.0437→0.0978 (0.45×), engram q6 0.2188→0.3152 (0.69×); family sum 0.4577→0.7612
  (0.60×, **cut −66 %**, bar −20 % missed). M 1..6 sums all slower (0.25–0.60×).
- **Exactness:** q8_0 bit-identical (0 diff); q5_K 11 outputs (5.08e-05 rel_l2); q6_K half-staging
  drift (1549/8063 outputs, 7.1–7.6e-04 rel_l2); determinism det=0 on all rows.
- **Why:** MPP matmul2d tile is min 8 tokens (half wasted at M=4) and q6/q5 decode ALU equals
  `gg_warr`'s lane-per-unit while `gg_warr_m4` already runs ~530 GB/s effective; run/barrier +
  half-staging overhead loses. q6 simdgroup 8×8×8 probe (gg_mmawk8 shape) also ~0.82×.
- **Step:** default path bit-identical → 0 % (bar ≥5 % missed); spec-OFF/22k unchanged
  (no association drift imposed). **Fixture:** not recorded (gate closed → default replay runs
  old path; probe worst rel_l2 recorded in report). kbench floors expected pass (old path).
- **A/B:** quiet `:8020` default arm 149-new parity (doc predicted 2327.3 vs 2334.5 ms; code
  1925.8 vs 1993.9; hello 144.3 vs 144.7) → step 0 %, no regression; probe (`RADIANCE_GG_NARROW=1`)
  +7.5 % doc slower. `:8000` restored + smoke `back online.`; `:8020` free.
- **Gate/push:** gate **`165d81edb1639500` PASS** (build-host 28.4 s, build-mac 5.0 s, smoke-mac
  ok); fork `night/150-decode-verify-tensor` pushed; `mac_free_150` touched; **no merge**.
