# 89b — Fix the moe_gemm_ggml dx guard rejected in 89 review

**Status:** in progress
**Branch:** `night/89b-moe-dx-kw-guard`
**Base:** `night/89-moe-gemm-ggml-port` (`38c7491f`)
**Date:** 2026-12-21.

## Kickoff brief

Task as understood: slice 89's review rejected one correctness defect and one stale comment in
`libr4d/r4d_ggml_wmma.hip`. At `K=3072` (`nb=12`), `iq2w_kw(K)` returns `4`, so
`r4d_ggml_wmma_moe` computes `tpb=2` and `gx=N/32` while `iq2w_moe_dx_kernel` still indexes
one 16-column tile per `blockIdx.x` and reduces with a fixed 8-partial order: an `AR<=2`
decode would write only half the N columns and would not match the gemm sum order. The
`iq2w_moe_dx_kernel` comment also still claims all 32 lanes store unconditionally while the
code stores only `lane < 16`.

Plan: add `iq2w_kw(K) == 8 &&` to the `dx` condition in `r4d_ggml_wmma_moe`; statically check
the `K=3072` (`nb=12`, `kw=4`) fall-through through the `sa`/`ls` and walk paths (grid and
kw-partial sum order); correct the stale dx-kernel comment without changing the store; run
the `radiance-1214-hip` gate and host `ref_test`/`deepseek41_test`/`arch_test` from the
gated build; write this report with the exact diff, reachability evidence, gate digest, test
output and no-GPU note; append one `MEMORY.md` line; commit and push the branch to `fork`.

Acceptance: `iq2w_kw(K) == 8` guards the dx launch; `K=3072` (`nb=12`, `kw=4`) does not
select the dx kernel and no half-N or sum-order mismatch remains; stale comment corrected;
diff against base touches only `libr4d/r4d_ggml_wmma.hip`,
`docs/reports/89b-moe-dx-kw-guard.md`, `MEMORY.md`; `radiance-1214-hip` gate digest quoted;
host tests pass; branch pushed to `fork`; daily `:8010` healthy, resident model answering,
`serve-watchdog.timer` active, no GPU opened.
