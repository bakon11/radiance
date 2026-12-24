# 112 — decode step-time bench + the next decode lever

**Status:** ready
**Size:** M · **Base:** `mac/metal` @ `5c87c81b` · **Branch:** `night/112-decode-stepbench` · **Mac is FREE now.**
**Deadline: report + push by 11:30 CST.**

## What

110 falsified the additive-launch-floor theory (−266 launches → 0 tok/s). Decode is ~39 tok/s
doc vs TF 94.8 (`docs/plans/decode-parity.md`, `docs/reports/110-decode-launches.md`). The open
question is now **where the decode step's real wall goes, per family**:
`mhc_mix` (86 calls), `gemm_nt_ggml` (282), `moe_gemm_ggml` (80), the logits path, the
draft/verify split.

## How

1. **Measure, don't guess:** `--profile-ops` (now has a `launch` column) on the decode pass at
   T=6 (verify band) and T=36 via `:8020`, plus a direct row bench of the real per-family
   shapes (decode geometry, not prefill): kernel ms vs call count → the true per-family wall.
   (`RADIANCE_LAUNCH_PROBE=1` gives per-pass launches + host wall.)
2. Pick the **single biggest wall** and land **one** lever for it — bench-first, bit-exact or a
   stated deterministic re-baseline. Candidates to check against the numbers: `mhc_mix`
   single-launch/strided batch (86 calls), same-shape `gemm_nt_ggml` grouping (282), the
   `moe_gemm_ggml` decode row (80), draft pass (147 launches).
3. kbench as 110 (rows_ggml 22/22, rec78, rec91c_attn*); fixture for any new kernel name;
   paired quiet battery (same window; TF may be stopped — restore after; `:8020` killed).
4. Report `docs/reports/112-decode-stepbench.md` (the table is the main deliverable even if no
   lever lands) + Result + `MEMORY.md` line; gate; push fork `night/112-decode-stepbench`;
   **no merge**.

## Acceptance

- A per-family decode wall table (ms, calls, ms/call, share) at T=6 for base `5c87c81b`.
- Best-effort lever: at least a benched answer to "what would X buy"; if a lever clears the
  noise, commit it with kbench + paired battery + gate PASS.
- No prefill regression, no drift.

## Constraints

- `:8020` only, killed after; AMD `:8010` untouched; TF stop/restore handle in
  `docs/reports/104-doc-drift.md`; ccache gate env as 103; codeberg 504 → retry push.
