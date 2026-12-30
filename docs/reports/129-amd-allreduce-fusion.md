# Slice 129 — AMD TP4 all_reduce engine fusion (PARK)

Base: `night/128-deepseek-metal-indexer 13c8cb1a`; branch `night/129-amd-allreduce-fusion`.
AMD R9700 ×4, TP4, 130k prompt (130,013 tok), decoder prompt `arm-e2e.yaml` (spec 5) for HE/GSM/decode;
`arm-P1-e2e.yaml` (spec OFF) for 130k.

## Profile call sites (confirmed fresh at :8011 on freeze-like branch? see note)

- 6,380 `all_reduce` calls / 81 geometry instances on 4 ranks (4-rank sum 13,743 ms, matching 112's 13,751 ms).
- Every row-parallel linear output is followed by `mhc_post_collapse_rmsnorm` (`pcn_f`):
  - attention `attn_output_b` → `pcn_f` (per layer, 39)
  - MoE `ffn_down_shexp` → next layer's `pcn` (except layers 0, 13 after Engram and last layer, 37)
- TP4 exact graph: `ar_pcn_a` (MoE→post-collapse-rmsnorm) fused only when `T <= 32` (`kArPcnMaxRows`);
  `ar_pcn_f` (attention→pcn) only `g.world == 3 || m.ar_pcn6` — **not at 4 ranks**.
- Existing 4-rank fused rows: `ar_mhc_post_collapse_rmsnorm_4rank` (5938, exact), `_4rank_ti8` (5956),
  `ar_mhc_post_4rank` (5970), `ar_mhc_post_4rank_ti8` (5976), `ar_rmsnorm_quant_i8_4rank` (5932).
- All prefill (M=12288) pairs are unfused in stock graph; decode (M<=32) uses `ar_pcn_a`/`ar_pcn_f`
  for world3/6 and `ar_pcn_a` only at TP4 exact.

## Changes

- `arch/deepseek41/deepseek41.cpp`: TP4 exact wire declares/issues attention pair `ar_pcn_f`
  (`g.world == 4 && g.wire_exact`), same as world3/6; test count updated (2→5 per rank).
- `kernelcommon/rad_ar_entry.h`, `libr4d/r4d_ar_mhc_pcn.hip`, `libr4d/r4d_ds41_elem_shapes.inc`,
  `libr4d/r4d_rows.cpp`: extended `ar_mhc_post_collapse_rmsnorm` 3/4/6-rank rows to `M <= 65535`
  (was 32); rows>32 use two-shot tail with a row-striding epilogue over <=32 blocks (one-shot wide
  kept behind `RADIANCE_AR_PCN_WIDE=1` for measurement). Exact wire only.
- `kernelcommon/rad_gpu_ar_twoshot_Nrank_ti8.h`: added the missing `const int* weights` parameter
  to the 4-rank ti8 definition so the exported symbol matches `r4d.h` (fixes unresolved
  `r4d_ar_twoshot_4rank_ti8` at plugin load on a clean build).
- `arch/common/rad_block_moe_q.h`: guard `gemm_nt_ggml_gated` declaration by
  `rad_op_declared` (no HIP row exists; main-line builds otherwise fail boot with "no device kernel").
- Final candidate keeps prefill fusion off (stock `T <= 32` gates restored after measurement below);
  only decode TP4 exact attention pair is wired, plus the generic M support in the kernel.

## 130k prefill measurement (why PARK)

Extending the 4-rank fused junction to prefill (M=12288) with the existing exact row is **slower**:
- two-shot tail path: 32.07 s (profiled), 31.62 s unprofiled (final candidate is also 31.62 s because
  branch base, not fusion, dominates)
- one-shot wide path (`RADIANCE_AR_PCN_WIDE=1`): 33.70 s (profiled)
- freeze reference same window: **26.55 s** unprofiled (exact `ff4bad565851cbeb…`), 112 profiled 26.76 s.

Root cause of the 5 s gap is the **branch base vs daily freeze**, not this slice:
- freeze (`PROVENANCE sourceHead 6e2c0f15`, daily line with slice 87) has the gemm_nt_ggml form-table
  port; branch 128's main line lacks it (night/87 not an ancestor): same-window 4-rank profile
  `gemm_nt_ggml` **41.4 s vs 23.1 s** (engram row 2.85 s vs 0.58 s; e.g. `#57 blk.1.engram_kv`).
- candidate also emits `moe_gather_inv` (1.37 s) / `moe_scatter_inv` (49 ms) absent from freeze.
- all_reduce stays 13.7 s (12.9%) in both; fused prefill adds wire (tail 1.5N uncoded vs coded 1.12N)
  and limits the pcn epilogue to <=32 blocks, losing ~5.4 s vs separate coded AR + pcn.

## Gate / tests / e2e

- Harbor `radiance-1214-hip` PASS, digest **925e690a7b03a9cb**; ctest ref/arch/deepseek41/config **19/19 pass**.
- Quality (spec-ON `arm-e2e.yaml`): HE@164 candidate **158/164** vs freeze **159/164**; GSM@200 candidate
  **198/200** vs freeze **195/200** (both held; decode numerics differ slightly on branch base).
- 130k spec-OFF cold: candidate **31.62 s** vs freeze **26.55 s** (−19.1 %); both exact
  `req_sha256 0abe58c8…`, `text_sha256 ff4bad565851cbeb…`.
- 48-token decode ×3 (spec ON): candidate median **59.64 tok/s** (54.80/59.64/60.29), freeze **59.94**
  (54.42/59.94/60.56); candidate text `9b3540f9…` vs freeze `49e6c383…` (branch base/fused decode differs).

**Acceptance ≥5 % on 130k: not met → PARK.** Kernel KEEP stands, daily untouched.

## Harness

- AMD daily `:8010` restored READY (answers PASS: OK / 391), watchdog timer active/enabled.
  Restore required a symlink for `serve-ds41.sh`'s legacy MODEL existence check:
  `models/rad/deepseek/iq2/ds41-iq2xxs-iq3xxs36-39-abl075-vision.rad -> ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`
  (host config `daily-host.yaml` already points at atomic-uncensored; default in script is stale).
- Mac `:8000` untouched throughout.
- Artifacts: `/home/don/llms/models/research/radiance/a-b-129/` (probe/decode/he/gsm logs, gate.json).
