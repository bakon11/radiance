# 110 — decode launches: audit + glue fusion (slice A)

**Status:** ready
**Size:** M · **Base:** `night/109-decode-gemv` @ `fdcd8d29` (109 stacked; merged first if review passes) · **Branch:** `night/110-decode-launches`
**Deadline: report + push by 02:30 CST** (dress rehearsal + switch needs 04:00–05:30).

## What

Decode lever #2 from `docs/plans/decode-parity.md` (slice A). The decode step is launch-bound:
1,593 launches × 8.2 µs ≈ **13 ms/step** launch floor (17 %); ~425 glue calls
(norm/rope/kv/fill/swiglu/scatter) + 562 `gemm_nt_ggml` calls at ~14 µs each. TF's
`fused.metal` fuses phase-1 glue keeping bits; 91b's `gg_g8` batch removed 280 launches.

## How

1. **Audit first (cheap):** add a host launch counter + phase-wall probe on the decode path
   (`core/device/metal.cpp` `rad_metal_dispatch`) → report the real per-step call count and the
   draft/verify/host-advance split the reports can only infer (91: 1,593 / ~13 ms floor).
2. **Fuse/batch the cheapest repeating glue families without changing arithmetic** (order must be
   preserved; bit-exact):
   - same-shape `gemm_nt_ggml` call groups (562 calls) via the 91b `gg_g8` batch pattern;
   - per-layer glue pairs where the order is trivial (norm+rope / kv_store+fill / swiglu+scatter).
   Target **−500–800 launches**, −4 to −8 ms/step → **41–43 tok/s doc**.
3. kbench: `rows_ggml` 22/22, `rec78`, `rec91c_attn*`; fixture rows for any new kernel name.
4. Paired quiet battery (same window both rows; TF may be stopped — restore after; `:8020` killed;
   `qpre=qmid=qpost=maxq=0`), per-row tok/s + hashes.
5. Report `docs/reports/110-decode-launches.md` + Result + `MEMORY.md` line; gate final commit;
   push fork `night/110-decode-launches`. **No merge.**

## Acceptance (floors)

- Launch counter numbers before/after (audit table) + at least one fused/batched family landed
  with kbench and paired quiet battery; gate PASS; report; no prefill regression; no drift.
- **Stretch:** doc ≥ 44 tok/s, code ≥ 56.

## Constraints

- `:8020` only, killed after each batch; AMD `:8010` untouched; TF stop/restore handle in
  `docs/reports/104-doc-drift.md`; ccache gate env as 103; codeberg 504 → retry push.
- Don't touch `libr4d/r4d_ds41_ggml_dec.metal` (109's module) unless needed.
