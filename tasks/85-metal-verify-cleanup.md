# 85 — Verify-block cleanup: revert the MoE batch, deepen the last big spec-on rows, port sample_argmax

Size L · Base `mac/metal` @ `27479ace` · Branch `night/85-metal-verify-cleanup`
Harbor recipe: `radiance-mac`. Gate must be PASS (digest recorded) before finishing.
**Do NOT merge into `mac/metal`.** Commit + push `night/85-metal-verify-cleanup` to `fork`, fill Result + MEMORY.md.

## Where we are (slice 84 Result, quiet, Mac `:8020`, `mac84.yaml`)

- Spec ON quiet: `29x37` **131.46–132.23 tok/s** (22.7 ms/step, 3.0 tok/step; beats TF 94.8),
  `17x23` 47.66–47.86, haiku 10.52–10.53, `Hello` 17.65. Spec OFF unchanged (29×37 20.43–21.31).
  Four answers byte-identical; `mac/metal` @ `27479ace`, gate `8c35d94b5589eec9` PASS.
- **Verify-bound block 95.70 ms:** `gemm_nt_ggml` 25.71/547, **`moe_gemm_ggml` 22.59/80** (slice 84 batch
  branch — regressed from 19.7 due to warp divergence; separate-dispatch and pair-only variants were worse),
  `attn_sparse_sink` **10.43/43**, `gemm_nt` **9.12/62**, `logits_gemm_ggml` **6.44/2**, `mhc_mix` 3.74/86,
  host **`sample_argmax` 2.20/1**, `moe_gemm_q` 1.94/6, `stream_gate_add` 1.79/2, `cast` 1.79/12,
  `row_topk` 1.29/1, `rope_rows_roundtrip` 1.22/40, `mhc_post_collapse_rmsnorm` 1.06/38, `gemm_nt_f32` 1.04/46.
- **Proposal-only block 14.46 ms:** `gemm_nt` 4.72/43, `logits_gemm_ggml` 2.94/1, host `sample_argmax` 2.20/1,
  `moe_gemm_q` 1.92/6, `row_topk` 1.29/1, rest ≈0.
- `gemm_nt` is the bf16 non-quant GEMM row (`gemm_bf16_nt` ROW_DEV_NOTUNE at
  `libr4d/r4d_ds41_ggml_metal_rows.cpp:106`, dense row port from slice 77; `r4d_rows.cpp:4525+` are the
  GPU-generic rows — the Mac uses the NOTUNE row). `attn_sparse_sink` and `logits_gemm_ggml` rows are in
  `libr4d/r4d_ds41_attn.metal` / `r4d_ds41_ggml.metal` (83/84 touched the latter).

## Scope

1. **`moe_gemm_ggml` M=6 iq2/iq3:** revert slice 84's batch branch unless a cheap fix beats 19.7 ms/80
   (the regression is +2.9 ms on every verify step). Must end ≤ 19.7 ms; exact.
2. **`attn_sparse_sink` 10.43/43 (M=6):** the biggest non-GEMM verify row. Profile/inspect the kernel at M=6
   and cut it; keep the existing `precise::exp` semantics (pre-existing rel 5.34e-05 softmax diff vs libref is
   known — don't "fix" it into a different text).
3. **`gemm_nt` (bf16) 9.12/62 verify + 4.72/43 proposal:** 43–62 calls at 70–150 µs; check whether the Mac
   row is a naive kernel at small M and whether the M-batched `gg_mvb` idea (weights-once) applies to bf16
   too; exact scalar order.
4. **`logits_gemm_ggml` 6.44/2 (M=6, big vocab) + 2.94/1:** 3.2 ms/call at M=6 vs 0.7 ms at M=1 (slice 82).
   Check the M>1 path of this GGML row too — same M-batch opportunity; exact.
5. **Small rows if quick and safe:** `stream_gate_add` 1.79/2, `cast` 1.79/12, `rope_rows_roundtrip` 1.22/40,
   `mhc_post_collapse_rmsnorm` 1.06/38, `gemm_nt_f32` 1.04/46 — only if there is an obvious exact win; else
   leave for 86.
6. **Port host `sample_argmax` (2.20 ms/1) to an exact Metal row** — top remaining host fallback in both blocks.
7. Re-bench spec ON quiet (29×37, 17×23, Hello, haiku) and spec OFF (no regression), four answers
   byte-identical, refresh `--profile-ops`, kbench vs libref for touched rows (record exact/not), gate PASS,
   commit, push, Result + MEMORY.md.

## Discipline

- Quiet Mac bench: discard TensorFold-loaded runs; `:8020` only, `cache_n` 0, stop when done.
  Do NOT touch AMD `:8010` or TensorFold `:8000`/LaunchAgent.
- Build via `scripts/mac/mac-build.sh` (one rsync target `~/ai/src/radiance-mac`; outer `-j8` Mac job ok).
  SSH `-i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`.
- Harbor gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json --repo <worktree>`
  (evidence in `~/llms/research/harbor/.harbor/evidence/`). `/home` ~92% full: if the host build hits ENOSPC,
  remove `build-host` dirs in OLD merged worktrees (`.worktrees/night/72..84-*/build-host`, 15G each,
  recomputable) — never model files. Clean `.worktrees/night/84-metal-spec-batch-rows/build-host` if needed.
- Exactness: scalar summation order = libref; proof = kbench fixture + the four serve answers byte-identical
  (the slice-82 `uint4` bf16 x-load lesson: kbench passed, haiku changed → reverted). If haiku changes, revert.
- Pre-existing caveats unchanged: rec74 libref host `mhc_mix` hc=8 mismatch, 22 unrelated Metal `device_test`
  fails, `attn_sparse_sink` `precise::exp` rel 5.34e-05, stale iq2/iq3 `rows_*` fixtures, M=1-only MXFP4 fixture.
- Haiku acceptance 6/80 diagnosis and the prefill first-touch (`token_map` 2.07 s, `embed_lookup_ggml` 0.60 s)
  are slice 86/87 — do not chase them here.
