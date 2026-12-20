# 84 — Spec-batch rows: the M>1 verify trunk + the draft pass

Size L · Base `mac/metal` @ `f95d032e` · Branch `night/84-metal-spec-batch-rows`
Harbor recipe: `radiance-mac`. Gate must be PASS (digest recorded) before finishing.
**Do NOT merge into `mac/metal`.** Commit + push `night/84-metal-spec-batch-rows` to `fork`, fill Result + MEMORY.md.

## Where we are (slice 83 Result, quiet, Mac `:8020`, `mac83.yaml`)

- DSpark spec is ON (`num-speculative-tokens: 5`, `spec-ngram: 0`, `draft-hybrid: on`); four answers
  byte-identical to 82; spec-off numbers ~20.3 tok/s on 29×37 unchanged.
- Spec ON quiet: `29x37` **71.19–73.30 tok/s** (40.9–42.1 ms/token @ 3.0 tok/step), `17x23` 37.33–37.41,
  `Hello` 20.68–20.75, winter haiku 8.70–8.71 (acceptance 6/80 over 16 steps). TF live solo = 94.8 tok/s.
- Spec-on profile — **verify step 116.7 ms**: `gemm_nt_ggml` **39.5/562**, `moe_gemm_q` **20.2/6**,
  `moe_gemm_ggml` **19.7/80**, `attn` 10.4/43 (all M=6 — the 5 drafted + 1). **Proposal pass 30.8 ms**:
  `moe_gemm_q` **20.15/6** (65% of the pass), `gemm_nt` 4.78/46, `logits_gemm_ggml` 2.96/1,
  host `sample_argmax` **2.20/1** (top remaining fallback), `row_topk` 1.27/1 dev.

## Why

`gemm_nt_ggml` only takes the fast `gg_mv_rows` path at **M == 1** (`libr4d/r4d_ds41_ggml_metal.mm:194`);
M>1 (the verify batch) falls to the generic tiled kernel, which reads each weight block M times.
`moe_gemm_ggml` (iq2/iq3) does the same at M=6. `moe_gemm_q` (`moe_gemm_mxfp4a8` row,
`r4d_ds41_ggml_metal_rows.cpp:88`) is an M=6 MXFP4 path that costs 20 ms per pass on both halves of the step.
Batching the weight read across the M rows is the obvious exact-order win.

## Scope

1. **Verify-batch `gemm_nt_ggml` for M>1** (M=2..6): a batched exact-order path — load the quant block once,
   dot against all M x rows in the same scalar order the libref uses per row (same rule as `gg_mv_rows`;
   the scalar group order is what keeps greedy text identical — a reorder changed the haiku in 80/82).
   Register the M>1 variants in the rows table the same way 82 registered the M=1 `gg_mv_rows` buckets.
   Kill the 39.5 ms/step.
2. **`moe_gemm_ggml` iq2/iq3 at M=6** (19.7/80): same batching idea with the float grid tables.
3. **`moe_gemm_q` (moe_gemm_mxfp4a8) at M=6** (20.15/6 + 20.2/6): inspect why it's slow at M=6
   (occupancy / grid / per-row dispatch) and deepen it while keeping exactness. This is 50 ms of the
   combined step if counted twice — the single largest row in the spec-on profile.
4. If time remains: port host `sample_argmax` (2.20 ms/1) to an exact Metal row (last hot host fallback).
5. **Haiku acceptance 6/80**: one short diagnosis note for slice 85 (acceptance counters — is the draft head
   proposing badly and rejected, or is the hybrid path not engaged on that prompt; do not chase it).
6. Re-bench spec ON quiet (29×37, 17×23, Hello, haiku) and spec OFF (must not regress 20.3), four answers
   byte-identical, refresh `--profile-ops`, kbench vs libref on the touched rows (new fixtures where needed;
   record what is exact and what is not), harbor gate PASS, commit, push, Result + MEMORY.md.

## Discipline

- Quiet Mac bench: TensorFold in-flight requests inflate steps (discard those runs). `:8020` only,
  `cache_n` 0, stop it when done. Do NOT touch AMD `:8010` or TensorFold `:8000`/LaunchAgent.
- Build via `scripts/mac/mac-build.sh` (one rsync target `~/ai/src/radiance-mac`; no parallel Mac jobs).
  SSH `-i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`.
- Harbor gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json --repo <worktree>`
  (evidence lands in `~/llms/research/harbor/.harbor/evidence/`). **/home is ~91% full — if the host build
  hits ENOSPC, remove `build-host` dirs in OLD merged worktrees (`.worktrees/night/72..83-*/build-host`,
  15G each, recomputable) — never touch model files.**
- Exactness rule: scalar summation order must match libref; proof = kbench fixture exact + the four serve
  answers byte-identical. Watch the bf16 x-load lesson (82): a vectorised load can pass kbench and still
  change the haiku → if haiku changes, revert or fix before shipping.
- Pre-existing caveats unchanged: rec74 libref host `mhc_mix` hc=8 mismatch, 22 unrelated Metal `device_test`
  fails, `attn_sparse_sink` `precise::exp` softmax rel 5.34e-05, stale iq2/iq3 `rows_*` fixtures.
