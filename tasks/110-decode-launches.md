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

**Result:** probe + **−266 Metal dispatches a step** (1,600 → 1,334; verify 1,436→1,188,
context 17→11, draft 147→135; host advance 0 launches 0.006–0.28 ms) with six battery
contents byte-identical and no prefill regression; **doc decode parity 39.55 → 39.47 n/ms**
(the −266 launches did not convert to tok/s — additive 8.2 µs/launch does not hold at this
kernel mix). Landed: `rad_metal_launches()` counter in `rad_metal_dispatch` + `RADIANCE_LAUNCH_PROBE`
per-pass/advance probe + a `launch` column in `--profile-ops`; fused
`ds_norm_rope_rows_roundtrip` (3→1 launch, −100); one-launch `ds_moe_scatter` at T≤1024 (−86);
`mw.inv` / `moe_scatter_inv`+`moe_gather_inv` for DS41 (−80). kbench rows_ggml 22/22, rec78
40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144; paired quiet battery (TF frozen 91151, q
0/0/0/0, held 179.22/179.35 GiB) bit-exact. Report `docs/reports/110-decode-launches.md`;
gate **d9c82487c5caeaa1** PASS on `718e4a92`, docs gate **473d417652826736** PASS on `fae809b3`; stretch 44 tok/s NOT met; no merge.
